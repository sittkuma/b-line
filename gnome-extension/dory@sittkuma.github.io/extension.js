// Dory for GNOME: a shortcut that opens a small question window, and a top-bar menu that starts and stops the server.
//
//   server.js        the B-Line server: its state, start and stop (a systemd user service around the Podman container)
//   assistants.js    who answers; the place for further assistants, such as an agent
//   conversation.js  the questions and answers so far; goes on while the window is closed
//   prompt.js        the question window
//   format.js        requests, replies and formatting, without any GNOME in them

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import GObject from 'gi://GObject';
import Meta from 'gi://Meta';
import Shell from 'gi://Shell';
import St from 'gi://St';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as ModalDialog from 'resource:///org/gnome/shell/ui/modalDialog.js';
import * as PanelMenu from 'resource:///org/gnome/shell/ui/panelMenu.js';
import * as PopupMenu from 'resource:///org/gnome/shell/ui/popupMenu.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

import {DoryAssistant} from './assistants.js';
import {Conversation} from './conversation.js';
import {PromptDialog} from './prompt.js';
import {Server} from './server.js';

const STATUS = {
    stopped: 'Not running',
    loading: 'Loading the model…',
    ready: 'Ready',
    stopping: 'Stopping…',
    failed: "Couldn't start",
};
const THINKING = [['off', 'Off'], ['medium', 'Efficient'], ['full', 'Full']];

const Indicator = GObject.registerClass(
class DoryIndicator extends PanelMenu.Button {
    _init(extension) {
        super._init(0.0, 'Dory');
        this._extension = extension;
        this._settings = extension.getSettings();
        this._icon = new St.Icon({icon_name: 'user-available-symbolic', style_class: 'system-status-icon'});
        this.add_child(this._icon);

        this._status = new PopupMenu.PopupMenuItem('', {reactive: false});
        this.menu.addMenuItem(this._status);
        this._run = this.menu.addAction('', () => extension.toggleServer());
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this.menu.addAction('Ask a Question…', () => extension.openPrompt());
        this._page = this.menu.addAction('Open Chat Page', () => extension.openChatPage());
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this._loops = this._choices([1, 2, 3, 4].map(n => [n, String(n)]), value => this._settings.set_int('loops', value));
        this._thinking = this._choices(THINKING, value => this._settings.set_string('thinking', value));
        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());
        this.menu.addAction('Settings…', () => extension.openPreferences());

        // a server started by hand shows up when the menu opens
        this.menu.connect('open-state-changed', (menu, open) => {
            if (open)
                extension.server.refresh().catch(logError);
        });
        this._settings.connectObject('changed', () => this.update(), this);
        this.update();
    }

    _choices(values, set) {
        const item = new PopupMenu.PopupSubMenuMenuItem('');
        item._choices = values.map(([value, label]) => [value, label, item.menu.addAction(label, () => set(value))]);
        this.menu.addMenuItem(item);
        return item;
    }

    _show(item, title, chosen) {
        for (const [value, label, choice] of item._choices) {
            choice.setOrnament(value === chosen ? PopupMenu.Ornament.CHECK : PopupMenu.Ornament.NONE);
            if (value === chosen)
                item.label.text = `${title}: ${label}`;
        }
    }

    update() {
        const {server, conversation} = this._extension;
        const state = server.state;
        const busy = state === 'loading' || state === 'stopping' || conversation.busy;
        this._status.label.text = state === 'ready' && conversation.busy ? 'Answering…' : STATUS[state];
        this._icon.icon_name = {
            ready: 'user-available-symbolic', failed: 'dialog-warning-symbolic',
            loading: 'content-loading-symbolic', stopping: 'content-loading-symbolic',
        }[state] ?? 'user-offline-symbolic';
        this._icon.style_class = busy ? 'system-status-icon dory-busy' : 'system-status-icon';
        this.accessible_name = `Dory, ${this._status.label.text}`;
        this._run.label.text = state === 'ready' || state === 'loading' ? 'Stop Server' : 'Start Server';
        this._run.setSensitive(state !== 'stopping');
        this._page.visible = state === 'ready';
        this._show(this._loops, 'Loops', this._settings.get_int('loops'));
        this._show(this._thinking, 'Thinking', this._settings.get_string('thinking'));
        // a server without a choice of loops would ignore it
        this._loops.setSensitive(state !== 'ready' || server.maxLoops > 0);
    }

    destroy() {
        this._settings.disconnectObject(this);
        super.destroy();
    }
});

export default class DoryExtension extends Extension {
    enable() {
        this._settings = this.getSettings();
        this.server = new Server(this._settings, () => {
            this.conversation.serverChanged();
            this._update();
        });
        this._assistant = new DoryAssistant(this._settings, this.server);
        this.conversation = new Conversation(this.server, this._assistant, () => this._update(),
            answer => this._answered(answer));
        this._indicator = new Indicator(this);
        Main.panel.addToStatusArea(this.uuid, this._indicator);
        Main.wm.addKeybinding('ask', this._settings, Meta.KeyBindingFlags.IGNORE_AUTOREPEAT,
            Shell.ActionMode.NORMAL | Shell.ActionMode.OVERVIEW, () => this.openPrompt());
        // only at login, not each time the screen is unlocked, which enables extensions again
        if (this._settings.get_boolean('start-at-login') && Main.layoutManager._startingUp) {
            this._startId = GLib.timeout_add_seconds(GLib.PRIORITY_LOW, 10, () => {
                this._startId = 0;
                this.server.start().catch(error => this._failed(error));
                return GLib.SOURCE_REMOVE;
            });
        }
    }

    disable() {
        if (this._startId)
            GLib.source_remove(this._startId);
        this._startId = 0;
        Main.wm.removeKeybinding('ask');
        this.conversation.destroy();
        this._prompt?.destroy();
        this._prompt = null;
        this._indicator.destroy();
        this._indicator = null;
        this._assistant.destroy();
        this._assistant = null;
        this.server.destroy();  // the server itself keeps running
        this.server = null;
        this.conversation = null;
        this._settings = null;
    }

    openPrompt() {
        this._prompt ??= new PromptDialog(this.conversation, this._settings, this._assistant.name);
        if (this._prompt.state !== ModalDialog.State.OPENED && this._prompt.state !== ModalDialog.State.OPENING)
            this._prompt.open();
        this.server.refresh().catch(logError);
    }

    toggleServer() {
        const running = this.server.state === 'ready' || this.server.state === 'loading';
        const action = running ? this.server.stop() : this.server.start();
        action.catch(error => this._failed(error));
    }

    openChatPage() {
        const page = this.dir.get_child('chat.html').get_uri();
        try {
            Gio.AppInfo.launch_default_for_uri(`${page}?server=${encodeURIComponent(this.server.url)}`,
                global.create_app_launch_context(0, -1));
        } catch (error) {
            Main.notifyError("Dory couldn't open the chat page", error.message);
        }
    }

    _update() {
        this._indicator?.update();
        if (this._prompt)
            this._prompt.update();
    }

    _answered(answer) {
        if (!answer || this._prompt?.state === ModalDialog.State.OPENED)
            return;
        Main.notify('Dory has answered', answer.length > 200 ? `${answer.slice(0, 200)}…` : answer);
    }

    _failed(error) {
        if (this._settings)
            Main.notifyError('Dory', error.message);
    }
}

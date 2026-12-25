// Dory's settings window: the shortcut, the answers and the server.

import Adw from 'gi://Adw';
import Gdk from 'gi://Gdk';
import Gio from 'gi://Gio';
import GObject from 'gi://GObject';
import Gtk from 'gi://Gtk';
import {ExtensionPreferences} from 'resource:///org/gnome/Shell/Extensions/js/extensions/prefs.js';

const THINKING = [['off', 'Off'], ['medium', 'Efficient'], ['full', 'Full (can take minutes)']];

// A row showing a shortcut, with a button to change it.
const ShortcutRow = GObject.registerClass(
class DoryShortcutRow extends Adw.ActionRow {
    _init(settings, key, title, subtitle) {
        super._init({title, subtitle});
        this._settings = settings;
        this._key = key;
        this._label = new Gtk.ShortcutLabel({disabled_text: 'None', valign: Gtk.Align.CENTER});
        this.add_suffix(this._label);
        const change = new Gtk.Button({label: 'Change…', valign: Gtk.Align.CENTER});
        change.connect('clicked', () => this._capture());
        this.add_suffix(change);
        this.set_activatable_widget(change);
        const id = settings.connect(`changed::${key}`, () => this._show());
        this.connect('destroy', () => settings.disconnect(id));
        this._show();
    }

    _show() {
        this._label.accelerator = this._settings.get_strv(this._key)[0] ?? '';
    }

    // A dialog that takes the next key combination pressed; Escape cancels it, Backspace removes the shortcut.
    _capture() {
        const dialog = new Adw.Window({modal: true, transient_for: this.get_root(), default_width: 420, title: this.title});
        const content = new Adw.ToolbarView({
            content: new Adw.StatusPage({
                icon_name: 'preferences-desktop-keyboard-shortcuts-symbolic',
                title: 'Press the new shortcut',
                description: 'A function key, or a key with Ctrl, Alt or Super. Backspace removes the shortcut, Escape cancels.',
            }),
        });
        content.add_top_bar(new Adw.HeaderBar());
        dialog.set_content(content);
        const keys = new Gtk.EventControllerKey();
        keys.connect('key-pressed', (controller, keyval, keycode, state) => {
            const mods = state & Gtk.accelerator_get_default_mod_mask();
            const functionKey = keyval >= Gdk.KEY_F1 && keyval <= Gdk.KEY_F35;
            if (!mods && keyval === Gdk.KEY_BackSpace)
                this._settings.set_strv(this._key, []);
            else if ((mods || functionKey) && Gtk.accelerator_valid(keyval, mods))
                this._settings.set_strv(this._key, [Gtk.accelerator_name_with_keycode(null, keyval, keycode, mods)]);
            else if (keyval !== Gdk.KEY_Escape)
                return Gdk.EVENT_STOP;
            dialog.close();
            return Gdk.EVENT_STOP;
        });
        dialog.add_controller(keys);
        dialog.present();
    }
});

function numberRow(settings, key, title, subtitle, lower, upper, step) {
    const row = new Adw.SpinRow({title, subtitle, adjustment: new Gtk.Adjustment({lower, upper, step_increment: step})});
    settings.bind(key, row, 'value', Gio.SettingsBindFlags.DEFAULT);
    return row;
}

function textRow(settings, key, title) {
    const row = new Adw.EntryRow({title, text: settings.get_string(key), show_apply_button: true});
    row.connect('apply', () => settings.set_string(key, row.text));
    return row;
}

export default class DoryPreferences extends ExtensionPreferences {
    fillPreferencesWindow(window) {
        const settings = this.getSettings();
        const page = new Adw.PreferencesPage();
        window.add(page);

        const asking = new Adw.PreferencesGroup({title: 'Asking'});
        asking.add(new ShortcutRow(settings, 'ask', 'Open the question window', 'Works everywhere'));
        page.add(asking);

        const answers = new Adw.PreferencesGroup({title: 'Answers'});
        answers.add(numberRow(settings, 'loops', 'Loops', 'More are better, fewer are faster', 1, 4, 1));
        const thinking = new Adw.ComboRow({title: 'Thinking', model: Gtk.StringList.new(THINKING.map(([, label]) => label))});
        thinking.selected = Math.max(0, THINKING.findIndex(([value]) => value === settings.get_string('thinking')));
        thinking.connect('notify::selected', () => settings.set_string('thinking', THINKING[thinking.selected][0]));
        answers.add(thinking);
        answers.add(numberRow(settings, 'max-tokens', 'Longest answer', 'In tokens, thinking included', 64, 32768, 256));
        answers.add(textRow(settings, 'instructions', 'Instructions'));
        page.add(answers);

        const server = new Adw.PreferencesGroup({
            title: 'Server',
            description: 'The model and more server options are in ~/.config/bline-dory2.env',
        });
        const login = new Adw.SwitchRow({title: 'Start at login', subtitle: 'The server holds about 11 GB of memory while it runs'});
        settings.bind('start-at-login', login, 'active', Gio.SettingsBindFlags.DEFAULT);
        server.add(login);
        server.add(textRow(settings, 'server-url', 'Address'));
        page.add(server);
    }
}

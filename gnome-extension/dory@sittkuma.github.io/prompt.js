// The question window: one entry, the answer under it, and a line that says what is going on.

import Clutter from 'gi://Clutter';
import GObject from 'gi://GObject';
import Pango from 'gi://Pango';
import St from 'gi://St';
import * as ModalDialog from 'resource:///org/gnome/shell/ui/modalDialog.js';

import {markup} from './format.js';

const THINKING = {off: 'no thinking', medium: 'efficient thinking', full: 'full thinking'};

export const PromptDialog = GObject.registerClass(
class DoryPromptDialog extends ModalDialog.ModalDialog {
    _init(conversation, settings, name) {
        // it closes with Escape; the extension keeps it and opens it again
        super._init({styleClass: 'dory-dialog', destroyOnClose: false});
        this._conversation = conversation;
        this._settings = settings;
        this._name = name;

        this._question = new St.Label({style_class: 'dory-head'});
        this._question.clutter_text.set({line_wrap: true, ellipsize: Pango.EllipsizeMode.END});
        this._answer = new St.Label({style_class: 'dory-answer', x_expand: true, reactive: true, can_focus: true});
        this._answer.clutter_text.set({
            line_wrap: true, line_wrap_mode: Pango.WrapMode.WORD_CHAR, ellipsize: Pango.EllipsizeMode.NONE,
            selectable: true, reactive: true,
        });
        const box = new St.BoxLayout({x_expand: true});
        box.add_child(this._answer);
        this._scroll = new St.ScrollView({
            style_class: 'dory-scroll', child: box, x_expand: true,
            hscrollbar_policy: St.PolicyType.NEVER, vscrollbar_policy: St.PolicyType.AUTOMATIC,
        });
        this._entry = new St.Entry({style_class: 'dory-entry', can_focus: true, x_expand: true});
        this._status = new St.Label({style_class: 'dory-status'});
        this._status.clutter_text.set({line_wrap: true, ellipsize: Pango.EllipsizeMode.NONE});
        for (const child of [this._question, this._scroll, this._entry, this._status])
            this.contentLayout.add_child(child);
        this._entry.clutter_text.connect('activate', () => this._ask());
        this.setInitialKeyFocus(this._entry);
        this.update();
    }

    open(...args) {
        const opened = super.open(...args);
        this.update();
        return opened;
    }

    update() {
        const {question, answer, status, busy, error} = this._conversation;
        this._question.visible = !!question;
        this._question.text = question;
        this._scroll.visible = !!answer;
        if (answer !== this._shown) {
            this._shown = answer;
            const adjustment = this._scroll.vadjustment;
            const atEnd = adjustment.value + adjustment.page_size >= adjustment.upper - 40;
            this._answer.clutter_text.set_markup(markup(answer));
            if (busy && atEnd)
                adjustment.value = adjustment.upper;
        }
        const thinking = this._settings.get_string('thinking');
        const loops = this._settings.get_int('loops');
        this._status.text = status || `${loops} ${loops === 1 ? 'loop' : 'loops'}, ${THINKING[thinking]}`;
        this._entry.hint_text = question ? 'Ask a follow-up' : `Ask ${this._name}`;
        this._entry.accessible_name = this._entry.hint_text;

        // the buttons are made again only when they change, so none loses the keyboard focus while an answer comes in
        const kind = busy ? 'busy' : answer ? 'answer' : question && error ? 'error' : 'empty';
        if (kind === this._kind)
            return;
        this._kind = kind;
        const buttons = {
            busy: [['Stop', () => this._conversation.stop()]],
            answer: [['New Question', () => this._new()], ['Copy', () => this._copy()]],
            error: [['New Question', () => this._new()], ['Try Again', () => this._conversation.ask(question).catch(logError)]],
            empty: [],
        }[kind];
        this.setButtons([...buttons, ['Close', () => this.close()]].map(([label, action]) => ({
            label, action, ...label === 'Close' ? {key: Clutter.KEY_Escape} : {},
        })));
        this._entry.grab_key_focus();
    }

    _ask() {
        const question = this._entry.text.trim();
        if (!question)
            return;
        this._entry.text = '';
        this._conversation.ask(question).catch(logError);
    }

    _new() {
        this._conversation.clear();
        this._entry.text = '';
        this._entry.grab_key_focus();
    }

    _copy() {
        St.Clipboard.get_default().set_text(St.ClipboardType.CLIPBOARD, this._conversation.answer);
        this._status.text = 'Copied';
    }
});

// The conversation behind the question window. It lives on while the window is closed, so a slow answer keeps coming
// and is there when the window opens again.

import Gio from 'gi://Gio';

export class Conversation {
    // onChange is called on every change; onAnswered(text) when an answer is complete.
    constructor(server, assistant, onChange, onAnswered) {
        this._server = server;
        this._assistant = assistant;
        this._onChange = onChange;
        this._onAnswered = onAnswered;
        this.clear();
    }

    // Forgets everything, and ends an answer still coming.
    clear() {
        this.cancel();
        this._messages = [];
        this.question = '';
        this.answer = '';
        this.status = '';
        this.error = false;
        this._onChange?.();
    }

    get busy() {
        return !!this._cancellable;
    }

    cancel() {
        this._cancellable?.cancel();
        this._cancellable = null;
    }

    // Asks, after starting the server when it doesn't run. The question waits until the model is loaded.
    async ask(question) {
        this.cancel();
        const cancellable = this._cancellable = new Gio.Cancellable();
        // of an answer that never came only the question is left: the new one replaces it
        if (this._messages.at(-1)?.role === 'user')
            this._messages.pop();
        this._messages.push({role: 'user', content: question});
        this.question = question;
        this.answer = '';
        this.error = false;
        const current = () => this._cancellable === cancellable;
        const say = status => {
            if (current()) {
                this.status = status;
                this._onChange?.();
            }
        };
        let done = null;
        try {
            if (this._server.state !== 'ready') {
                say('Starting the server and loading the model…');
                await this._ready(cancellable);
            }
            say('Reading the question…');
            done = await this._assistant.ask(this._messages, {
                thinking: () => {
                    if (this.status !== 'Thinking…')
                        say('Thinking…');
                },
                text: part => {
                    if (!current())
                        return;
                    this.answer = this.answer ? this.answer + part : part.trimStart();
                    say('Answering…');
                },
            }, cancellable);
        } catch (error) {
            if (!current())
                return;  // cancelled, or cleared: whoever did that has set what shows
            this.error = true;
            say(error.message);
            this._server.refresh().catch(logError);
        }
        if (!current())
            return;
        this._keepAnswer();
        this._cancellable = null;
        if (done) {
            const speed = done.tokens > 1 && done.seconds > 0 ? `${((done.tokens - 1) / done.seconds).toFixed(1)} tokens/s` : '';
            this.status = done.cut ? 'Cut off at the longest answer set in the settings' : speed;
            this._onAnswered?.(this.answer);
        }
        this._onChange?.();
    }

    // Ends the answer where it is and keeps what came.
    stop() {
        if (!this.busy)
            return;
        this._keepAnswer();
        this.cancel();
        this.status = 'Stopped';
        this._onChange?.();
    }

    // The server's state changed: a question may be waiting for it.
    serverChanged() {
        const waiting = this._waiting;
        if (!waiting)
            return;
        if (this._server.state === 'ready')
            waiting.resolve();
        else if (this._server.state === 'failed' || this._server.state === 'stopped')
            waiting.reject(new Error("The server didn't start. To see why, run: journalctl --user -u bline-dory2 -e"));
    }

    destroy() {
        this._onChange = null;
        this._onAnswered = null;
        this.cancel();
    }

    _keepAnswer() {
        if (this.answer)
            this._messages.push({role: 'assistant', content: this.answer});
    }

    async _ready(cancellable) {
        await this._server.refresh();
        if (this._server.state === 'ready')
            return;
        if (this._server.state !== 'loading')
            await this._server.start();
        if (this._server.state === 'ready')
            return;
        let id = 0;
        try {
            await new Promise((resolve, reject) => {
                this._waiting = {resolve, reject};
                id = cancellable.connect(() => reject(new Error('Cancelled')));
            });
        } finally {
            this._waiting = null;
            // not from inside the cancelled handler: disconnect waits for it
            if (id && !cancellable.is_cancelled())
                cancellable.disconnect(id);
        }
    }
}

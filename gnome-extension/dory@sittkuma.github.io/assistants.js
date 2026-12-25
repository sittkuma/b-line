// Who answers a question. The question window knows only this much of an assistant, so another one (an agent such as
// pi, or Dory with tools) is another class here and nothing else changes:
//
//   name                             what the window calls it
//   async ask(messages, on, cancellable)
//       messages: [{role: 'user' | 'assistant', content}], the conversation so far, the question last
//       on.thinking()                 it is thinking
//       on.text(part)                 more of the answer
//       resolves to {tokens, seconds, cut}; rejects with an Error whose message is shown as it is
//       cancellable: a Gio.Cancellable; cancelling ends the answer where it is
//
// An assistant that acts on the desktop must have each action confirmed by the user in the window first: what it reads
// (a page, a file, a tool's output) can carry instructions of its own.

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Soup from 'gi://Soup?version=3.0';

import {errorMessage, parseEvent, requestBody} from './format.js';

export class DoryAssistant {
    constructor(settings, server) {
        this.name = 'Dory';
        this._settings = settings;
        this._server = server;
        // a long prompt is read for minutes before the first word: no timeout
        this._session = new Soup.Session({timeout: 0, idle_timeout: 0});
    }

    async ask(messages, on, cancellable) {
        const body = requestBody(messages, {
            loops: this._settings.get_int('loops'),
            thinking: this._settings.get_string('thinking'),
            maxTokens: this._settings.get_int('max-tokens'),
            instructions: this._settings.get_string('instructions'),
        }, this._server.maxLoops);
        const message = Soup.Message.new('POST', `${this._server.url}/v1/chat/completions`);
        if (!message)
            throw new Error('The server address in the settings is not a valid address.');
        message.set_request_body_from_bytes('application/json',
            new GLib.Bytes(new TextEncoder().encode(JSON.stringify(body))));

        const stream = await new Promise((resolve, reject) =>
            this._session.send_async(message, GLib.PRIORITY_DEFAULT, cancellable, (session, result) => {
                try {
                    resolve(session.send_finish(result));
                } catch (error) {
                    reject(error);
                }
            }));
        const lines = new Gio.DataInputStream({base_stream: stream, close_base_stream: true});
        const nextLine = () => new Promise((resolve, reject) =>
            lines.read_line_async(GLib.PRIORITY_DEFAULT, cancellable, (source, result) => {
                try {
                    const [line] = source.read_line_finish_utf8(result);
                    resolve(line);
                } catch (error) {
                    reject(error);
                }
            }));

        try {
            if (message.get_status() !== Soup.Status.OK) {
                const all = [];
                for (let line = await nextLine(); line !== null; line = await nextLine())
                    all.push(line);
                throw new Error(errorMessage(message.get_status(), all.join('\n')));
            }
            let first = 0, last = 0, tokens = 0, cut = false;
            for (let line = await nextLine(); line !== null; line = await nextLine()) {
                const event = parseEvent(line);
                if (!event)
                    continue;
                if (event.text || event.reasoning) {
                    last = GLib.get_monotonic_time();
                    first ||= last;
                }
                if (event.reasoning)
                    on.thinking();
                if (event.text)
                    on.text(event.text);
                if (event.finish)
                    cut = event.finish === 'length';
                tokens = event.usage?.completion_tokens ?? tokens;
            }
            return {tokens, seconds: (last - first) / 1e6, cut};
        } finally {
            lines.close_async(GLib.PRIORITY_DEFAULT, null, null);
        }
    }

    destroy() {
        this._session.abort();
    }
}

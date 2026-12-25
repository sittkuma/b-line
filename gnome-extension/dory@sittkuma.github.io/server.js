// The B-Line server: whether it runs, and starting and stopping it.
//
// It runs as the systemd user service bline-dory2.service, which runs scripts/b390-dory2.sh serve (the Podman
// container). systemd says when the service comes and goes; the server's own /v1/models says when the model is loaded.
// A server started by hand in a terminal is noticed too, when something asks (refresh).

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Soup from 'gi://Soup?version=3.0';

const UNIT = 'bline-dory2.service';
const CONTAINER = 'bline-dory2';
const SYSTEMD = 'org.freedesktop.systemd1';

export class Server {
    // onChange is called whenever state changes: stopped, loading, ready, stopping or failed.
    constructor(settings, onChange) {
        this._settings = settings;
        this._onChange = onChange;
        this._session = new Soup.Session({timeout: 5});
        this._cancellable = new Gio.Cancellable();
        this._unit = 'inactive';
        this._answers = false;
        this._state = 'stopped';
        this.maxLoops = 0;
        this._signalId = Gio.DBus.session.signal_subscribe(SYSTEMD, 'org.freedesktop.DBus.Properties',
            'PropertiesChanged', null, 'org.freedesktop.systemd1.Unit', Gio.DBusSignalFlags.NONE,
            (connection, sender, path) => {
                if (path === this._unitPath)
                    this._readUnit().catch(logError);
            });
        this._follow().catch(error => this._ignoreCancelled(error));
    }

    get state() {
        return this._state;
    }

    get url() {
        return this._settings.get_string('server-url').replace(/\/+$/, '');
    }

    async start() {
        try {
            await this._systemd('ResetFailedUnit', '(s)', [UNIT]).catch(() => {});
            await this._systemd('StartUnit', '(ss)', [UNIT, 'replace']);
        } catch (error) {
            Gio.DBusError.strip_remote_error(error);
            throw new Error(`The server's service can't be started: ${error.message}`);
        }
        await this._readUnit();
    }

    async stop() {
        if (this._unit === 'active' || this._unit === 'activating') {
            await this._systemd('StopUnit', '(ss)', [UNIT, 'replace']);
            return;
        }
        // started by hand: stop its container, and its script ends with it
        const process = Gio.Subprocess.new(['podman', 'stop', CONTAINER],
            Gio.SubprocessFlags.STDOUT_SILENCE | Gio.SubprocessFlags.STDERR_PIPE);
        const [, , stderr] = await new Promise((resolve, reject) =>
            process.communicate_utf8_async(null, this._cancellable, (p, result) => {
                try {
                    resolve(p.communicate_utf8_finish(result));
                } catch (error) {
                    reject(error);
                }
            }));
        if (!process.get_successful())
            throw new Error(stderr.trim() || 'Podman could not stop the container.');
        await this.refresh();
    }

    // Asks the server itself, for a state that may have changed without systemd: one request.
    async refresh() {
        const message = Soup.Message.new('GET', `${this.url}/v1/models`);
        let answers = false;
        if (message) {
            try {
                const bytes = await new Promise((resolve, reject) =>
                    this._session.send_and_read_async(message, GLib.PRIORITY_DEFAULT, this._cancellable, (s, result) => {
                        try {
                            resolve(s.send_and_read_finish(result));
                        } catch (error) {
                            reject(error);
                        }
                    }));
                if (message.get_status() === Soup.Status.OK) {
                    const model = JSON.parse(new TextDecoder().decode(bytes.get_data())).data?.[0];
                    this.maxLoops = model?.max_loops ?? 0;
                    answers = true;
                }
            } catch (error) {
                if (error.matches?.(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
                    return;
                // refused or not ready: no server yet
            }
        }
        this._answers = answers;
        this._update();
    }

    destroy() {
        this._cancellable.cancel();
        Gio.DBus.session.signal_unsubscribe(this._signalId);
        if (this._timer)
            GLib.source_remove(this._timer);
        this._timer = 0;
        this._session.abort();
        this._onChange = null;
    }

    async _follow() {
        // without Subscribe systemd sends no signals; it is counted per connection, so other users keep theirs
        await this._systemd('Subscribe', null, []);
        const [path] = await this._systemd('LoadUnit', '(s)', [UNIT]);
        this._unitPath = path;
        await this._readUnit();
        await this.refresh();
    }

    async _readUnit() {
        if (!this._unitPath)
            return;
        const reply = await this._call(this._unitPath, 'org.freedesktop.DBus.Properties', 'Get',
            new GLib.Variant('(ss)', ['org.freedesktop.systemd1.Unit', 'ActiveState']));
        const [value] = reply.recursiveUnpack();
        this._unit = value;
        if (value !== 'active' && value !== 'activating')
            this._answers = false;
        this._update();
    }

    _update() {
        if (!this._onChange)
            return;
        let state = 'stopped';
        if (this._unit === 'deactivating')
            state = 'stopping';
        else if (this._answers)
            state = 'ready';
        else if (this._unit === 'active' || this._unit === 'activating')
            state = 'loading';
        else if (this._unit === 'failed')
            state = 'failed';
        // the model loads after the service has started: ask every second until the server answers
        if (state === 'loading' && !this._timer) {
            this._timer = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 1, () => {
                if (this._state !== 'loading') {
                    this._timer = 0;
                    return GLib.SOURCE_REMOVE;
                }
                this.refresh().catch(logError);
                return GLib.SOURCE_CONTINUE;
            });
        }
        if (state !== this._state) {
            this._state = state;
            this._onChange();
        }
    }

    async _systemd(method, signature, args) {
        const reply = await this._call('/org/freedesktop/systemd1', 'org.freedesktop.systemd1.Manager', method,
            signature ? new GLib.Variant(signature, args) : null);
        return reply.deepUnpack();
    }

    _call(path, iface, method, parameters) {
        return new Promise((resolve, reject) => Gio.DBus.session.call(SYSTEMD, path, iface, method, parameters, null,
            Gio.DBusCallFlags.NONE, -1, this._cancellable, (connection, result) => {
                try {
                    resolve(connection.call_finish(result));
                } catch (error) {
                    reject(error);
                }
            }));
    }

    _ignoreCancelled(error) {
        if (!error.matches?.(Gio.IOErrorEnum, Gio.IOErrorEnum.CANCELLED))
            console.warn(`Dory: ${error.message}`);
    }
}

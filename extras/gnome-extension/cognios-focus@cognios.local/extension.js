// CogniOS Focus: answers "which window has focus?" on the session bus.
// Bus name org.cognios.Focus, object /org/cognios/Focus,
// method GetFocused() -> (pid: u, wm_class: s). pid is 0 when no window has focus.
import Gio from 'gi://Gio';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const IFACE = `
<node>
  <interface name="org.cognios.Focus">
    <method name="GetFocused">
      <arg type="u" direction="out" name="pid"/>
      <arg type="s" direction="out" name="wm_class"/>
    </method>
  </interface>
</node>`;

export default class CogniOSFocusExtension extends Extension {
    enable() {
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this);
        this._dbus.export(Gio.DBus.session, '/org/cognios/Focus');
        this._nameId = Gio.bus_own_name_on_connection(
            Gio.DBus.session, 'org.cognios.Focus', Gio.BusNameOwnerFlags.NONE, null, null);
    }

    disable() {
        if (this._nameId) {
            Gio.bus_unown_name(this._nameId);
            this._nameId = 0;
        }
        if (this._dbus) {
            this._dbus.unexport();
            this._dbus = null;
        }
    }

    GetFocused() {
        const win = global.display.get_focus_window();
        if (!win)
            return [0, ''];
        return [win.get_pid() > 0 ? win.get_pid() : 0, win.get_wm_class() ?? ''];
    }
}

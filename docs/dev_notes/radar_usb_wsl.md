# Connecting the TI radar to WSL

The radar talks to the PC over a Silicon Labs CP2105 dual USB-to-UART bridge (`10c4:ea70`). It shows up as two serial ports: the **Enhanced** port is the CLI (config) port and the **Standard** port is the data port.

**You don't need to install a Silicon Labs driver inside WSL.** The `cp210x` driver is already in the WSL kernel. WSL just can't see USB devices by default, so we pass the radar through from Windows with [usbipd-win](https://github.com/dorssel/usbipd-win).

## One-time setup

1. **Install usbipd-win on Windows.** In an admin PowerShell:
   ```powershell
   winget install --interactive --exact dorssel.usbipd-win
   ```
   Then close and reopen PowerShell.
2. **Add yourself to the `dialout` group in WSL** so you can open the serial ports without sudo:
   ```bash
   sudo usermod -aG dialout $USER
   ```
   Then restart WSL by running `wsl --shutdown` in PowerShell and reopening the terminal. You can check it worked with `groups`.
3. **Share the radar.** Plug in the radar, then in PowerShell:
   ```powershell
   usbipd list
   ```
   Find the line `10c4:ea70  Enhanced Com Port, Standard Com Port` and note its BUSID (for example `1-10`). In an **admin** PowerShell, run:
   ```powershell
   usbipd bind --busid 1-10
   ```
   This setting is kept for that device on that USB port. If you plug the radar into a different USB port, run `bind` again with the new BUSID.

## Every time (after plugging in or rebooting)

Attach the radar to WSL. This step doesn't need admin. You can run it in PowerShell:

```powershell
usbipd attach --wsl --busid 1-10
```

or from inside WSL:

```bash
"/mnt/c/Program Files/usbipd-win/usbipd.exe" attach --wsl --busid 1-10
```

While the radar is attached to WSL, Windows can't use it. To give it back to Windows, run `usbipd detach --busid 1-10`.

## Check that it worked

```bash
lsusb | grep 10c4        # Silicon Labs CP2105 Dual UART Bridge
ls -l /dev/ttyUSB*       # /dev/ttyUSB0 (CLI) and /dev/ttyUSB1 (data), group dialout
uv run python -c "from vt_radar.recording_utils.record_tlv import find_com_ports; print(find_com_ports())"
# -> ('/dev/ttyUSB0', '/dev/ttyUSB1')
```

Then start a viewer, for example the energy viewer (see [energy_viewer_guide.md](../energy_viewer_guide.md)):

```bash
uv run python scripts/viewer/live_energy.py --reference data/quality/room1_reference.npz
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `usbipd: error: Access denied` on `bind` | Run it from an admin PowerShell. From WSL you can run `powershell.exe -Command "Start-Process 'C:\Program Files\usbipd-win\usbipd.exe' -ArgumentList 'bind','--busid','1-10' -Verb RunAs -Wait"` and accept the UAC prompt. |
| `attach` says `already attached to a client`, but there's no `/dev/ttyUSB*` (usually after `wsl --shutdown`) | Windows still has the radar attached to the old WSL instance. Run `usbipd detach --busid 1-10`, then `attach` again. |
| `usbipd list` shows the radar as `Not shared` | You haven't run `bind` yet for this USB port. Do step 3 of the one-time setup. |
| You attached the radar but there's no `/dev/ttyUSB*` | Run `dmesg \| tail` to see what happened. Try `sudo modprobe cp210x`. If the module is missing, run `wsl --update` in PowerShell. |
| `Permission denied` on `/dev/ttyUSB0` | You're not in the `dialout` group. Do step 2 of the one-time setup. |
| The viewer says "Radar not found on any serial port" | Run `uv run python -m serial.tools.list_ports -v`. The port descriptions should contain "Enhanced"/"Standard", or have VID:PID `10C4:EA70`. |
| No plot window appears | The viewers use matplotlib, which needs WSLg (built into Windows 11). Run `wsl --update`. |
| The viewer runs but no window appears, and even `python -c "import tkinter; tkinter.Tk().update()"` hangs | The WSLg display server is stuck. Run `wsl --shutdown` in PowerShell, reopen WSL, then run `usbipd detach --busid 1-10` and `usbipd attach` again (after a restart, Windows still thinks the radar is attached to the old WSL instance). |

To use the radar from Windows Python instead of WSL, detach it from WSL and install the [Silicon Labs CP210x VCP driver](https://www.silabs.com/developer-tools/usb-to-uart-bridge-vcp-drivers) on Windows. The ports will then show up as `COMx`.

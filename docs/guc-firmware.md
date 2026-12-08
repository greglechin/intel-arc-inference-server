# GuC firmware for two cards

Running one model over two B70s (`--parallel tp` or `pp`) needs the cards' GuC firmware at version 70.83.0 or newer.
One card runs on any version.

## What the GuC is

The GuC (graphics micro-controller) is a small processor on the card with its own firmware. The `xe` kernel driver
does not hand work to the card's engines itself: it sends messages to the GuC, which schedules the work, handles
priorities and resets engines that hang.

The firmware is not part of the kernel. The kernel loads it at boot from `/lib/firmware/xe/bmg_guc_70.bin.zst`,
which comes from the distribution's `linux-firmware` package. A new kernel therefore still runs whatever GuC the
distribution shipped: Ubuntu 26.04 ships 70.58.0 (its `linux-firmware` snapshot is from March 2026), while Intel
released 70.60, 70.65, 70.72.1 and 70.83.0 (November 2026) since.

## What goes wrong with an older GuC

With GuC 70.58.0 a two-card prompt pass hangs a card now and then. Measured on kernel 7.4-rc6: Qwen3.8-Flash-Next
`tp` hung in 4 of 5 loads at its first 8192-row prompt chunk, Inkling 2 Mini `tp` at 4k in 1 of 2. The GuC stops
reading the driver's messages, a copy job the driver queued never starts, and after 5 s the kernel resets the card.
The kernel log shows:

```
xe 0000:05:00.0: [drm] Tile0: GT0: Check job timeout: seqno=..., guc_id=0, not started
xe 0000:05:00.0: [drm] Tile0: GT0: reset queued from guc_exec_queue_timedout_job [xe]
```

and the engine stops with `ZE_RESULT_ERROR_DEVICE_LOST` (or a `zeCommandListHostSynchronize` error `0x70000001`).

With GuC 70.83.0 the same runs were clean: Flash-Next `tp` 10 of 10 loads, Inkling `tp` 10 of 10.

## Check the version

```sh
sudo journalctl -k -b | grep "GuC firmware"
```

prints a line per card and engine group, for example
`Using GuC firmware from xe/bmg_guc_70.bin version 70.83.0`.

## Update it

Keep a copy of the current file, fetch the newest one from linux-firmware, compress it the way the kernel expects,
put it in place, rebuild the initramfs (the `xe` driver can load from it at boot) and reboot:

```sh
sudo cp /lib/firmware/xe/bmg_guc_70.bin.zst ~/bmg_guc_70.bin.zst.old
curl -L -o /tmp/bmg_guc_70.bin https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/xe/bmg_guc_70.bin
zstd -19 -f /tmp/bmg_guc_70.bin -o /tmp/bmg_guc_70.bin.zst
sudo cp /tmp/bmg_guc_70.bin.zst /lib/firmware/xe/bmg_guc_70.bin.zst
sudo update-initramfs -u
sudo reboot
```

After the reboot, check the version again. On distributions without `update-initramfs` (Fedora, Arch), rebuild the
initramfs with `sudo dracut -f` or `sudo mkinitcpio -P`.

A distribution `linux-firmware` update writes its own file over this one: check the version after such an update.
To go back, copy `~/bmg_guc_70.bin.zst.old` to `/lib/firmware/xe/bmg_guc_70.bin.zst`, rebuild the initramfs and
reboot.

The Docker image uses the host's kernel and firmware, so the update is made on the host.

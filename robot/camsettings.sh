#!/bin/bash
# LoopWatt P1 camera settings. Run before every recording/trial session (settings reset on replug/reboot).
F=/dev/v4l/by-id/usb-USB_Camera_USB_Camera_20250807114148-video-index0
W=/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0
v4l2-ctl -d $F --set-ctrl=power_line_frequency=2,auto_exposure=1,exposure_time_absolute=40,gain=0,white_balance_automatic=0,white_balance_temperature=4500,backlight_compensation=0
v4l2-ctl -d $W --set-ctrl=power_line_frequency=2,auto_exposure=1,exposure_dynamic_framerate=0,exposure_time_absolute=40,gain=0,white_balance_automatic=0,white_balance_temperature=4500,backlight_compensation=12
for d in $F $W; do v4l2-ctl -d $d --get-ctrl=auto_exposure,exposure_time_absolute,white_balance_automatic,white_balance_temperature,gain,power_line_frequency | tr "\n" " "; echo; done

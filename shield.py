"""Stage 4: a bounded shield. Compare no shield, the stop-shield and a bounded shield
(prediction fades out over 800 ms, command slew limited to 1.2 rad/s).
Safety here = no lurch: peak joint speed stays under 2x the nominal path's peak speed.
Threshold fixed before looking at results. Tracking error (RMS, peak deviation) is reported as the cost."""
import numpy as np, pandas as pd, netlink
e, kf = netlink.tune(); netlink.KF_Q, netlink.KF_R, netlink.KF_GAIN = kf
print("VREF %.2f rad/s, VLIM %.2f rad/s" % (netlink.VREF, netlink.VLIM))
rows = []
for bo in (0, 30, 60, 100):
    for sh in (False, True, "bounded"):
        for st in ("hold", "extrap", "kalman"):
            err, pk, sf, vp = netlink.run_cfg(st, sh, 0.05, 50, True, 777, blackout=bo, ret_all=True)
            rows.append(dict(blackout_ms=bo * 10, shield={False: "none", True: "stop", "bounded": "bounded"}[sh], strategy=st,
                             rms_cm=err.mean(), peak_dev_cm=pk.mean(), over10cm=(pk > netlink.VIOL).mean(),
                             peak_speed=vp.mean(), lurch=(vp > netlink.VLIM).mean()))
pd.DataFrame(rows).to_csv("shield_results.csv", index=False)

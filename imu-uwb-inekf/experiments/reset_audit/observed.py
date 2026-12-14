"""Order checks on recorded UWB. Reuse the existing 15-state kernels unchanged."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'evidence'
OUT.mkdir(exist_ok=True)


def clocks():
    root = Path('E:/datasets/dataset/flight-dataset/csv-data')
    records = []
    for f in sorted(root.rglob("*.csv")):
        stamps = pd.read_csv(f, usecols=["t_tdoa"], float_precision="round_trip").t_tdoa.dropna()
        freq = stamps.value_counts()
        records.append(dict(name=f.stem, packets=len(stamps), repeated_epochs=(freq > 1).sum(),
                            max_size=freq.max(), extra=len(stamps)-len(freq)))
    assert len(records) == 79
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/'clocks.csv', index=False)
    print(len(frame), 'recordings,', frame.packets.sum(), 'packets,',
          frame.repeated_epochs.sum(), 'repeated epochs, max width', frame.max_size.max(), flush=True)


def uncertainty(sensors, init):
    """Formal constant-velocity prefix covariance under independent 0.15 m noise."""
    from streams import PREFIX, RANGE_SD
    z = sensors[2]
    z = z[z[:, 0] <= PREFIX]
    dt = z[:, :1] - PREFIX
    delta = init[1][:3] + dt*init[1][3:] - sensors[3][z[:, 1].astype(int)]
    g = delta/np.linalg.norm(delta, axis=1)[:, None]
    H = np.hstack([g*dt, g])
    return RANGE_SD**2 * np.linalg.inv(H.T@H)


def flights():
    sys.path.insert(0, str(HERE.parent / "heading_transfer"))
    from evaluate import source, initial, init_args, diff, reverse, p, m, DRONES, ARMS
    from absolute import epoch, replay, FORWARD, REVERSE, BATCH
    from streams import PREFIX
    rows = []
    for name in DRONES:
        sensors, truth, _ = source(name)
        ref = p.reference(truth, 0.)
        init = initial(sensors)
        formal = uncertainty(sensors, init)
        z = sensors[2]
        packet = z[z[:, 0] == z[z[:, 0] > PREFIX, 0][0]]
        assert len(packet) == 8 and np.linalg.norm(sensors[4]) == 0.
        orig = init_args(sensors, init, 0.)
        flipped = reverse(z)
        for label, sy, sp in [('wide', 2., .5), ('scale', 1., .1),
                              ('30deg', np.pi/6, .1), ('15deg', np.pi/12, .1),
                              ('5deg', np.pi/36, .1), ('fit2', 2., None), ('fit1', 1., None)]:
            physical = m.util.PHYSICAL.copy()
            physical[2, 2] = sy**2
            if sp is None:
                physical[3:9, 3:9] = formal
            else:
                physical[6:9, 6:9] = np.eye(3)*sp**2
            X = orig[5]
            T = m.k.mapping(X)
            P = T@physical@T.T
            if label == 'wide':
                np.testing.assert_allclose(P, orig[6])
            for method, policy in [('GG', FORWARD), ('EE', FORWARD), ('GG', BATCH)]:
                mode = ARMS[method]
                def update(frame, size):
                    Y, S, b = X, P, orig[7]
                    for j in range(0, 8, size):
                        Y, S, b, _, _ = epoch(Y, S, b, frame[j:j+size], sensors[3],
                                              sensors[4], frame[0, 0], orig[-1], *mode)
                    return np.arctan2(Y[1, 0], Y[0, 0])
                width = 8 if policy == BATCH else 1
                a = update(packet, width)
                b = update(packet[::-1].copy(), width)
                yaw0 = np.arctan2(X[1, 0], X[0, 0])
                def deg(rad):
                    return np.degrees(np.angle(np.exp(1j*rad)))
                args = (*orig[:6], P, *orig[7:], *mode)
                f, accepted, rejected, fail = replay(*args, policy)
                r, _, _, fail2 = (replay(*args[:2], flipped, *args[3:], BATCH)
                                  if policy == BATCH else replay(*args, REVERSE))
                assert not (fail or fail2)
                order = diff(f, r)[f[:, 0] >= p.START]
                forward, backward = p.score(f, ref), p.score(r, ref)
                rows.append(dict(name=name, prior=label, sy=sy, sp_xy=np.sqrt(np.trace(physical[6:8,6:8])/2),
                                 method='Batch' if policy == BATCH else method, first=deg(a-yaw0),
                                 first_reverse=deg(b-yaw0), first_gap=abs(deg(a-b)),
                                 order_rms=np.mean(order**2)**.5, order_max=order.max(),
                                 yaw=forward['yaw'], yaw_reverse=backward['yaw'], xy=forward['xy'],
                                 xy_reverse=backward['xy'], kept=accepted, rejected=rejected))
        print(name, 'done', flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(OUT/'flights.csv', index=False)
    print(data.groupby(['prior','method'])[['first_gap','order_rms','yaw','xy']].mean().round(5))
    assert data.query("method=='Batch'").order_max.max() < 1e-5


if __name__ == '__main__':
    if sys.argv[1] == "clocks":
        clocks()
    elif sys.argv[1] == "flights":
        flights()
    else:
        raise ValueError('choose clocks or flights')

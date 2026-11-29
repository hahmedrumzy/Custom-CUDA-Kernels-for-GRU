import argparse
import time
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from GRU_Kernel import KERNEL_READY, custom_gru
except ImportError:
    KERNEL_READY, custom_gru = False, None

ready = KERNEL_READY and custom_gru is not None and DEVICE == "cuda"


def naive_gru(x, w_ih, w_hh, b_ih, b_hh):
    batch, seq_len, _ = x.shape
    h = x.new_zeros(batch, w_hh.shape[1])
    gi_all = x @ w_ih.T + b_ih
    outputs = []
    for t in range(seq_len):
        gi = gi_all[:, t]
        gh = h @ w_hh.T + b_hh
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h = (1 - z) * n + z * h
        outputs.append(h)
    return torch.stack(outputs, dim=1)


def load_liquidity_gru(path):
    """GRU layer of the trained TimeSeriesGRU, from torch.save(model.state_dict(), path)."""
    sd = torch.load(path, map_location=DEVICE)
    sd = {k[len("gru."):]: v for k, v in sd.items() if k.startswith("gru.")}
    assert "weight_ih_l1" not in sd, "one layer only"
    gru = nn.GRU(sd["weight_ih_l0"].shape[1], sd["weight_hh_l0"].shape[1], batch_first=True)
    gru.load_state_dict(sd)
    return gru.to(DEVICE).eval()


def params_of(gru):
    return gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0


def time_fn(fn, warmup=10, iters=50):
    """Mean milliseconds per call (CUDA events on GPU, perf_counter on CPU)."""
    for _ in range(warmup):
        fn()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000 / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="state_dict of the trained TimeSeriesGRU")
    args = parser.parse_args()

    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name()})" if DEVICE == "cuda" else ""))
    torch.manual_seed(0)
    if args.weights:
        gru = load_liquidity_gru(args.weights)
        print(f"liquidity GRU: trained weights from {args.weights}")
    else:
        gru = nn.GRU(22, 16, batch_first=True).to(DEVICE).eval()
        print("liquidity GRU: random weights, same shape (pass --weights for the trained model)")
    if not ready:
        print("custom kernel not available: KERNEL_READY is False, the import failed, or no GPU")

    configs = [(32, 20), (32, 100), (256, 100), (1024, 100)]
    header = f"{'batch':>6} {'seq':>5} | {'naive ms':>9} {'fallback ms':>12} {'cuDNN ms':>9}"
    if ready:
        header += f" {'custom ms':>10} {'vs naive':>9} {'vs cuDNN':>9}"
    print("\n" + header)

    for batch, seq_len in configs:
        x = torch.randn(batch, seq_len, gru.input_size, device=DEVICE)
        with torch.no_grad():
            ref = gru(x)[0]
            assert torch.allclose(naive_gru(x, *params_of(gru)), ref, atol=1e-5), "naive wrong"
            if ready:
                assert torch.allclose(custom_gru(x, *params_of(gru))[0], ref, atol=1e-5), "custom wrong"

            t_naive = time_fn(lambda: naive_gru(x, *params_of(gru)))
            if DEVICE == "cuda":
                torch.backends.cudnn.enabled = False
                t_fb = time_fn(lambda: gru(x))
                torch.backends.cudnn.enabled = True
            else:
                t_fb = float("nan")
            t_ref = time_fn(lambda: gru(x))

            row = f"{batch:>6} {seq_len:>5} | {t_naive:>9.3f} {t_fb:>12.3f} {t_ref:>9.3f}"
            if ready:
                t_c = time_fn(lambda: custom_gru(x, *params_of(gru)))
                row += f" {t_c:>10.3f} {t_naive / t_c:>8.2f}x {t_ref / t_c:>8.2f}x"
        print(row)


if __name__ == "__main__":
    main()

"""
Command line interface.

  python cli.py embed    samples/song1_stereo_60s.wav out/stego.wav --key "my key" --msg "Hello DSP"
  python cli.py extract  out/stego.wav --key "my key"
  python cli.py evaluate samples/song1_stereo_60s.wav --key "my key" --msg "Hello DSP"
"""
import argparse
import os
import time

from stego import codec
from stego.attacks import lowpass_fir, mp3_roundtrip
from stego.wavio import read_audio, read_wav, write_wav


def evaluate(cover_path, key, message, out_dir="out", log=print):
    """Full pipeline: embed -> SNR -> extract clean / LPF 15 kHz / MP3 128k / MP3+LPF -> BER."""
    os.makedirs(out_dir, exist_ok=True)
    x, fs = read_wav(cover_path)
    t = time.time()
    y, info = codec.embed(x, fs, message, key)
    stego_path = os.path.join(out_dir, "stego.wav")
    write_wav(stego_path, y, fs)
    log(f"Cover        : {os.path.basename(cover_path)}  ({len(x) / fs:.1f} s, {fs} Hz, "
        f"{1 if x.ndim == 1 else x.shape[1]} ch)")
    log(f"Message      : {info['payload_bytes']} bytes, frame = {info['frame_seconds']:.1f} s, "
        f"copies in song = {info['copies']}")
    log(f"Stego file   : {stego_path}   (embed time {time.time() - t:.1f} s)")
    log(f"AUDIO QUALITY: SNR = {info['snr_db']:.2f} dB   (requirement > 35 dB)")
    log("")
    log(f"{'Condition':<22}{'offset':>7}{'sync t':>8}{'raw BER':>10}{'final BER':>11}  CRC  message")
    results = {}
    conditions = [
        ("clean stego", lambda s: s),
        ("low-pass 15 kHz", lambda s: lowpass_fir(s, fs, 15000)),
        ("MP3 128 kbps", lambda s: mp3_roundtrip(s, fs, 128)),
        ("MP3 128k + LPF 15k", lambda s: lowpass_fir(mp3_roundtrip(s, fs, 128), fs, 15000)),
    ]
    for name, attack in conditions:
        attacked = attack(y)
        res = codec.extract(attacked, fs, key)
        b = codec.ber(info["data_bits"], res)
        results[name] = (res, b)
        log(f"{name:<22}{res['offset']:>7}{res['sync_t']:>8.1f}{100 * b['raw_ber']:>9.2f}%"
            f"{100 * b['final_ber']:>10.2f}%  {'OK ' if res['crc_ok'] else 'BAD'}  {res['message']!r}")
    return info, results


def main():
    p = argparse.ArgumentParser(description="Spread-spectrum audio steganography")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("cover"); e.add_argument("out")
    e.add_argument("--key", required=True); e.add_argument("--msg", required=True)
    d = sub.add_parser("extract"); d.add_argument("stego"); d.add_argument("--key", required=True)
    v = sub.add_parser("evaluate"); v.add_argument("cover")
    v.add_argument("--key", required=True); v.add_argument("--msg", required=True)
    v.add_argument("--out", default="out")
    a = p.parse_args()

    if a.cmd == "embed":
        x, fs = read_wav(a.cover)
        y, info = codec.embed(x, fs, a.msg, a.key)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        write_wav(a.out, y, fs)
        print(f"Saved {a.out}   SNR = {info['snr_db']:.2f} dB   copies = {info['copies']}")
    elif a.cmd == "extract":
        y, fs = read_audio(a.stego)
        res = codec.extract(y, fs, a.key)
        print(f"Recovered message: {res['message']}")
        print(f"CRC check: {'OK' if res['crc_ok'] else 'FAILED'}   offset = {res['offset']}")
    else:
        evaluate(a.cover, a.key, a.msg, a.out)


if __name__ == "__main__":
    main()

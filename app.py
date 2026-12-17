"""
Audio Steganography GUI (Tkinter) - entry point of the Windows executable.

Tab 1  Hide     : cover WAV + message + key  -> stego WAV (+ SNR)
Tab 2  Recover  : stego WAV/MP3 + key        -> message (blind, no original needed)
Tab 3  Evaluate : full report: SNR + BER after MP3 128 kbps and 15 kHz low-pass
"""
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from stego import codec
from stego.attacks import lowpass_fir, mp3_bytes, mp3_roundtrip
from stego.wavio import read_audio, read_wav, write_wav


def app_dir():
    """Folder of the .exe (frozen) or of this script."""
    return os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))


def default_sample():
    for base in (app_dir(), getattr(sys, "_MEIPASS", "")):
        p = os.path.join(base, "samples", "song1_stereo_150s.wav")
        if os.path.exists(p):
            return p
    return ""


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hide a Message Inside a Song - Spread Spectrum Audio Steganography")
        self.geometry("980x700")
        self.minsize(860, 600)
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        out_dir = os.path.join(app_dir(), "output")
        self.cover = tk.StringVar(value=default_sample())
        self.key = tk.StringVar(value="DSP-secret-key")
        self.stego_out = tk.StringVar(value=os.path.join(out_dir, "stego.wav"))
        self.stego_in = tk.StringVar(value=os.path.join(out_dir, "stego.wav"))
        self.key2 = tk.StringVar(value="DSP-secret-key")
        self.status = tk.StringVar(value="Ready.")

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        nb.add(self._hide_tab(nb), text="  1. Hide message  ")
        nb.add(self._recover_tab(nb), text="  2. Recover message  ")
        nb.add(self._eval_tab(nb), text="  3. Quality & robustness report  ")
        ttk.Label(self, textvariable=self.status, anchor="w").pack(fill="x", padx=10, pady=4)

    # ---------------- widgets -----------------------------------------------
    def _file_row(self, parent, row, label, var, save=False, types=(("WAV", "*.wav"),)):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6)

        def browse():
            if save:
                p = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=types)
            else:
                p = filedialog.askopenfilename(filetypes=list(types) + [("All", "*.*")])
            if p:
                var.set(p)
        ttk.Button(parent, text="Browse...", command=browse).grid(row=row, column=2)

    def _hide_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        f.columnconfigure(1, weight=1)
        self._file_row(f, 0, "Cover song (16-bit WAV):", self.cover)
        ttk.Label(f, text="Secret key:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.key).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Label(f, text="Secret message:").grid(row=2, column=0, sticky="nw", pady=4)
        self.msg = tk.Text(f, height=5, wrap="word", font=("Segoe UI", 11))
        self.msg.grid(row=2, column=1, columnspan=2, sticky="ew", padx=6)
        self.after(100, self.msg.focus_set)          # start empty, cursor ready to type
        self.count = ttk.Label(f, text="")
        self.count.grid(row=3, column=1, sticky="e")
        self.msg.bind("<KeyRelease>", lambda e: self._update_count())
        self._update_count()
        self._file_row(f, 4, "Save stego WAV as:", self.stego_out, save=True)
        bar = ttk.Frame(f)
        bar.grid(row=5, column=1, sticky="w", pady=8)
        ttk.Button(bar, text="Hide message", command=self.on_hide).pack(side="left")
        ttk.Button(bar, text="Also save MP3 (128 kbps) copy", command=self.on_save_mp3).pack(side="left", padx=8)
        self.hide_log = tk.Text(f, height=14, font=("Consolas", 10))
        self.hide_log.grid(row=6, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(6, weight=1)
        return f

    def _recover_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        f.columnconfigure(1, weight=1)
        self._file_row(f, 0, "Stego audio (WAV or MP3):", self.stego_in,
                       types=(("Audio", "*.wav *.mp3"),))
        ttk.Label(f, text="Secret key:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.key2).grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(f, text="Recover message", command=self.on_recover).grid(row=2, column=1, sticky="w", pady=8)
        ttk.Label(f, text="Recovered message:").grid(row=3, column=0, sticky="nw")
        self.rec_msg = tk.Text(f, height=4, wrap="word", font=("Segoe UI", 12, "bold"))
        self.rec_msg.grid(row=3, column=1, columnspan=2, sticky="ew", padx=6)
        self.rec_log = tk.Text(f, height=5, font=("Consolas", 10))
        self.rec_log.grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(f, text="Despread bit values (correlation / local RMS): "
                          "blue = 1, red = 0. Far from the zero line = reliable.").grid(
            row=5, column=0, columnspan=3, sticky="w")
        self.canvas = tk.Canvas(f, height=180, bg="white", highlightthickness=1)
        self.canvas.grid(row=6, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(6, weight=1)
        return f

    def _eval_tab(self, nb):
        f = ttk.Frame(nb, padding=12)
        ttk.Label(f, text="Uses the cover song, message and key from tab 1. Embeds the message, "
                          "then attacks the stego file and decodes it blindly.").pack(anchor="w")
        ttk.Button(f, text="Run full report (SNR + BER after MP3 128k and LPF 15 kHz)",
                   command=self.on_eval).pack(anchor="w", pady=8)
        self.eval_log = tk.Text(f, font=("Consolas", 10))
        self.eval_log.pack(fill="both", expand=True)
        return f

    # ---------------- helpers -----------------------------------------------
    def _message(self):
        """Message text without the Enter key(s) pressed at the end."""
        return self.msg.get("1.0", "end-1c").rstrip("\r\n")

    def _update_count(self):
        n = len(self._message().encode("utf-8"))
        self.count.config(text=f"{n} / {codec.MAX_PAYLOAD} bytes",
                          foreground="red" if n > codec.MAX_PAYLOAD else "gray")

    def _write(self, widget, text, clear=False):
        def do():
            if clear:
                widget.delete("1.0", "end")
            widget.insert("end", text + "\n")
            widget.see("end")
        self.after(0, do)

    def _run(self, job):
        def wrapper():
            self.after(0, lambda: self.status.set("Working..."))
            try:
                job()
                self.after(0, lambda: self.status.set("Done."))
            except Exception as exc:  # show any error to the user
                msg = str(exc)
                self.after(0, lambda: (self.status.set("Error."), messagebox.showerror("Error", msg)))
        threading.Thread(target=wrapper, daemon=True).start()

    # ---------------- actions -----------------------------------------------
    def on_hide(self):
        cover, key, out = self.cover.get(), self.key.get(), self.stego_out.get()
        message = self._message()
        if not message.strip():
            messagebox.showinfo("Secret message", "Type the message you want to hide first.")
            return
        if not os.path.isfile(cover):
            messagebox.showinfo("Cover song", "Cover song not found:\n" + cover +
                                "\n\nPress 'Browse...' and pick a 16-bit WAV song "
                                "(samples\\song1_stereo_150s.wav).")
            return

        def job():
            t = time.time()
            x, fs = read_wav(cover)
            y, info = codec.embed(x, fs, message, key)
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            write_wav(out, y, fs)
            self._write(self.hide_log, f"Cover      : {cover}\n"
                                       f"             {len(x) / fs:.1f} s, {fs} Hz\n"
                                       f"Message    : {info['payload_bytes']} bytes  "
                                       f"(frame {info['frame_seconds']:.1f} s, {info['copies']} copies in the song)\n"
                                       f"Stego WAV  : {out}\n"
                                       f"SNR        : {info['snr_db']:.2f} dB  (target > 35 dB)\n"
                                       f"Time       : {time.time() - t:.2f} s\n", clear=True)
            self.after(0, lambda: (self.stego_in.set(out), self.key2.set(key)))
        self._run(job)

    def on_save_mp3(self):
        src = self.stego_out.get()
        if not os.path.isfile(src):
            messagebox.showinfo("No stego file yet", "Press 'Hide message' first, then save the MP3 copy.")
            return

        def job():
            y, fs = read_wav(src)
            dst = os.path.splitext(src)[0] + "_128k.mp3"
            with open(dst, "wb") as fh:
                fh.write(mp3_bytes(y, fs, 128))
            self._write(self.hide_log, f"MP3 copy   : {dst}  (try recovering from it in tab 2)")
        self._run(job)

    def on_recover(self):
        path, key = self.stego_in.get(), self.key2.get()
        if not os.path.isfile(path):
            messagebox.showinfo(
                "No stego file yet",
                "There is no stego file at:\n" + path + "\n\n"
                "Go to tab 1 and press 'Hide message' first (it creates this file),\n"
                "or press 'Browse...' and pick a stego WAV / MP3 file.")
            return
        if not key:
            messagebox.showinfo("Secret key", "Please type the secret key.")
            return

        def job():
            t = time.time()
            y, fs = read_audio(path)
            res = codec.extract(y, fs, key)
            dt = time.time() - t
            found = res["crc_ok"]

            def show():
                self.rec_msg.delete("1.0", "end")
                self.rec_msg.insert("1.0", res["message"] if found else "(no valid message found - wrong key or no hidden data)")
                self.rec_msg.config(foreground="dark green" if found else "red")
            self.after(0, show)
            self._write(self.rec_log, f"CRC-16 check : {'PASSED - message is exact' if found else 'FAILED'}\n"
                                      f"Sync offset  : {res['offset']} samples   (sync score t = {res['sync_t']:.1f})\n"
                                      f"Length field : {res['length']} bytes      decode time {dt:.2f} s\n"
                                      f"File format  : {'v1 (made with the old program, before FEC)' if res.get('format') == 1 else 'v2 (current)'}", clear=True)
            self.after(0, lambda: self._plot(res["soft"]))
        self._run(job)

    def _plot(self, soft):
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 300), max(c.winfo_height(), 120)
        mid = h / 2
        c.create_line(0, mid, w, mid, fill="gray")
        if len(soft) == 0:
            return
        scale = (h / 2 - 10) / (np.max(np.abs(soft)) + 1e-12)
        step = (w - 20) / len(soft)
        for i, v in enumerate(soft):
            xx = 10 + i * step
            yy = mid - v * scale
            col = "#1f6fd1" if v > 0 else "#d1361f"
            c.create_line(xx, mid, xx, yy, fill=col)
            c.create_oval(xx - 1.5, yy - 1.5, xx + 1.5, yy + 1.5, fill=col, outline=col)

    def on_eval(self):
        cover, key = self.cover.get(), self.key.get()
        message = self._message()
        log = self.eval_log
        if not message.strip():
            messagebox.showinfo("Secret message", "Type a message in tab 1 first.")
            return
        if not os.path.isfile(cover):
            messagebox.showinfo("Cover song", "Pick a cover song in tab 1 first.")
            return

        def job():
            self._write(log, "Running... (MP3 encoding takes a few seconds)", clear=True)
            x, fs = read_wav(cover)
            y, info = codec.embed(x, fs, message, key)
            self._write(log, f"Cover   : {os.path.basename(cover)}  ({len(x) / fs:.1f} s, {fs} Hz)")
            self._write(log, f"Message : {message!r}  ({info['payload_bytes']} bytes, {info['copies']} copies)")
            self._write(log, "")
            self._write(log, f"AUDIO QUALITY REPORT:  SNR = {info['snr_db']:.2f} dB   "
                             f"({'PASS' if info['snr_db'] > 35 else 'FAIL'}, requirement > 35 dB)")
            self._write(log, "")
            self._write(log, "ROBUSTNESS REPORT (blind decoding, key only):")
            self._write(log, f"{'Condition':<24}{'offset':>7}{'raw BER':>10}{'final BER':>11}  {'CRC':<5}recovered")
            self._write(log, "-" * 90)
            for name, attack in [("No attack", lambda s: s),
                                 ("Low-pass 15 kHz", lambda s: lowpass_fir(s, fs, 15000)),
                                 ("MP3 128 kbps", lambda s: mp3_roundtrip(s, fs, 128)),
                                 ("MP3 128k + LPF 15 kHz", lambda s: lowpass_fir(mp3_roundtrip(s, fs, 128), fs))]:
                res = codec.extract(attack(y), fs, key)
                b = codec.ber(info, res)
                self._write(log, f"{name:<24}{res['offset']:>7}{100 * b['raw_ber']:>9.2f}%"
                                 f"{100 * b['final_ber']:>10.2f}%  {'OK' if res['crc_ok'] else 'FAIL':<5}"
                                 f"{res['message'][:40]!r}")
            self._write(log, "")
            self._write(log, "raw BER   = channel errors: single-copy decisions of the sent (coded) bits, before any correction")
            self._write(log, "final BER = errors after combining copies + Viterbi error correction (target < 1 %)")
            self._write(log, "offset    = time shift found by cross-correlation (MP3 adds ~1105 samples delay)")
        self._run(job)


def selftest():
    """AudioStego.exe --selftest : headless check, writes output/selftest.txt (for testing on a clean PC)."""
    out_dir = os.path.join(app_dir(), "output")
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    x, fs = read_wav(default_sample())
    msg, key = "Self-test message مرحبا", "selftest-key"
    y, info = codec.embed(x, fs, msg, key)
    lines.append(f"SNR = {info['snr_db']:.2f} dB")
    passed = info["snr_db"] > 35
    for name, attack in [("none", lambda s: s), ("lpf15k", lambda s: lowpass_fir(s, fs)),
                         ("mp3_128k", lambda s: mp3_roundtrip(s, fs)),
                         ("mp3+lpf", lambda s: lowpass_fir(mp3_roundtrip(s, fs), fs))]:
        res = codec.extract(attack(y), fs, key)
        b = codec.ber(info, res)
        good = res["crc_ok"] and res["message"] == msg
        passed &= good
        lines.append(f"{name:<9} offset={res['offset']:<5} BER={100 * b['final_ber']:.2f}%  {'OK' if good else 'FAIL'}")
    lines.append("SELFTEST PASSED" if passed else "SELFTEST FAILED")
    with open(os.path.join(out_dir, "selftest.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        try:
            sys.exit(selftest())
        except Exception:
            import traceback
            os.makedirs(os.path.join(app_dir(), "output"), exist_ok=True)
            with open(os.path.join(app_dir(), "output", "selftest.txt"), "w", encoding="utf-8") as fh:
                fh.write("SELFTEST CRASHED\n" + traceback.format_exc())
            sys.exit(2)
    App().mainloop()

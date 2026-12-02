"""
이중 안테나 ICP 밀도 분포 시뮬레이터
====================================
두 RF 전원의 전력·주파수와 챔버·코일·가스 조건을 넣으면, icp_unified_model.py의 통합 모델
(코일 회로 → 흡수 전력 → 전자 에너지 수송 → 양극성 확산, 자기일관 반복)로 플라즈마 전자 밀도
분포를 계산해 그림과 수치로 보여준다.

  GUI 실행:   python icp_sim_tool.py
  명령줄 실행: python icp_sim_tool.py --P1 800 --P2 200 --f1 2 --f2 13.56 --out 결과/run1
              python icp_sim_tool.py --help        (모든 옵션)

필요 패키지: numpy, pillow (tkinter는 Python 기본 포함). scipy·matplotlib는 필요 없음.

그림의 의미
  - 흡수 전력 p(r,z): 코일 턴 + 플라즈마 링 800개 회로를 풀어 얻은 값(2차원 계산값).
  - 전자 밀도 n(r,z): 반경 방향 n(r)은 계산값(z 평균). 축 방향 모양은 계산하지 않고,
    '포물선 + 위·아래 가장자리 h_L' 분포를 가정해 펼쳐 그린 것이다.
"""
import argparse
import csv
import io
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import icp_unified_model as M  # noqa: E402

# ============================================================== 입력값 (사용자 단위)
DEFAULTS = dict(
    P1=500.0, P2=500.0,            # W
    f1=2.0, f2=13.56,              # MHz
    phase=0.0,                     # deg (동일 주파수일 때만 의미)
    Pmax=1000.0,                   # W (응답행렬·도달 범위 계산용 전원 최대 출력)
    p_mTorr=10.0, Tg=300.0,        # mTorr, K
    R=20.0, L=10.0, r_w=15.0, h=2.5,   # cm
    inner="4, 6", outer="14, 16",  # cm (턴 반경, 쉼표 구분)
    rho=3.0,                       # mm (도체 반경)
    lam_mode="tail", lam_cm=4.6,   # tail | bulk | local | custom
    transport="constant",          # constant | godyak
    n_iter=12,
)
LAM_MODES = [("tail", "꼬리 전자 추정 (하한, 기준)"), ("bulk", "벌크 전자 추정 (상한)"),
             ("local", "국소 가열 (λ_ε = 0)"), ("custom", "직접 입력 [cm]")]
TRANSPORTS = [("constant", "상수 이동도 (문서 기준)"), ("godyak", "Godyak 정합 (보정)")]


class SimError(Exception):
    pass


def parse_turns(s):
    try:
        vals = [float(x) / 100.0 for x in str(s).replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise SimError(f"코일 턴 반경을 읽을 수 없습니다: '{s}' (예: 4, 6)")
    if not vals:
        raise SimError("코일마다 턴 반경이 하나 이상 필요합니다.")
    return vals


def build_params(u):
    """사용자 입력(u) → 모델 파라미터 p, 전력, 위상."""
    p = dict(M.BASE)
    p.update(R=u["R"] / 100, L=u["L"] / 100, r_w=u["r_w"] / 100, h=u["h"] / 100,
             inner_turns=parse_turns(u["inner"]), outer_turns=parse_turns(u["outer"]),
             rho_wire=u["rho"] / 1000, p_mTorr=u["p_mTorr"], Tg=u["Tg"],
             f1=u["f1"] * 1e6, f2=u["f2"] * 1e6, transport=u["transport"])
    if abs(p["f1"] - p["f2"]) < 1.0:
        p["f2"] = p["f1"]
    P = (float(u["P1"]), float(u["P2"]))
    # ---- 입력 검사
    for k in ("R", "L", "r_w", "h", "rho", "p_mTorr", "Tg", "f1", "f2"):
        if not u[k] > 0:
            raise SimError(f"{k} 값은 0보다 커야 합니다.")
    if u["r_w"] > u["R"]:
        raise SimError("웨이퍼 반경은 챔버 반경보다 클 수 없습니다.")
    if min(P) < 0 or sum(P) <= 0:
        raise SimError("전력은 0 이상이어야 하고, 두 전력의 합은 0보다 커야 합니다.")
    turns = sorted(p["inner_turns"] + p["outer_turns"])
    if min(turns) <= p["rho_wire"]:
        raise SimError("턴 반경은 도체 반경보다 커야 합니다.")
    if any(b - a < 2 * p["rho_wire"] for a, b in zip(turns, turns[1:])):
        raise SimError("코일 턴끼리 겹칩니다. 턴 간격을 도체 지름보다 크게 잡으세요.")
    if max(turns) > 1.5 * p["R"]:
        raise SimError("코일 턴 반경이 챔버 반경의 1.5배를 넘습니다.")
    if u["lam_mode"] == "custom" and u["lam_cm"] < 0:
        raise SimError("λ_ε는 0 이상이어야 합니다.")
    return p, P, math.radians(u["phase"])


def lam_value(u, g):
    return {"tail": g["lam_eps_tail"], "bulk": g["lam_eps"], "local": 0.0}.get(u["lam_mode"], u["lam_cm"] / 100)


# ============================================================== 계산
def simulate(u):
    p, P, dphi = build_params(u)
    g = M.global_params(p)
    if not (0.55 < g["Te"] < 19.5):
        raise SimError(f"전자온도 계산이 범위를 벗어났습니다 (T_e = {g['Te']:.2f} eV). 압력·챔버 크기를 확인하세요.")
    lam = lam_value(u, g)
    t0 = time.time()
    r = M.run(P, p, dphi, lam_eps=lam, n_iter=int(u["n_iter"]))
    if r is None:
        raise SimError("이 위상차에서는 요청한 전력 조합을 두 포트 모두 양의 전력으로 만들 수 없습니다.\n"
                       "(동일 주파수의 상호 리액턴스 때문. 위상을 0° 또는 180° 근처로 두거나 주파수를 분리하세요.)")
    em, d = r["em"], r["drive"]
    Nr, Nz = p["Nr_em"], p["Nz_em"]

    # 2차원 흡수 전력 밀도 [W/m^3]
    q2d = np.zeros((Nr, Nz))
    coils = []
    P_coil = 0.0
    for f, I in d["I"]:
        sol = d["sols"][f]
        Ip = sol["Ip_unit"] @ I
        q2d += (0.5 * sol["Rp_ring"] * np.abs(Ip) ** 2).reshape(Nr, Nz)
        Pc = 0.5 * sol["Rcoil"] * np.abs(I) ** 2
        P_coil += float(Pc.sum())
        coils.append(dict(f=f, I_abs=np.abs(I).tolist(), Z=sol["Zeff"], P_coil=Pc.tolist()))
    q2d /= 2 * np.pi * em.rc[:, None] * em.dr * em.dz

    rt, n, S = r["rt"], r["n"], r["S"]
    dr = p["R"] / p["Nr_tr"]
    rb, rw = p["r_w"] / np.sqrt(2), p["r_w"]
    wm = rt < rw
    wt = rt[wm]
    n_w = n[wm]
    mean_w = float(np.sum(n_w * wt) / np.sum(wt))
    std_w = float(np.sqrt(np.sum((n_w - mean_w) ** 2 * wt) / np.sum(wt)))
    gen = float(np.sum(S * 2 * np.pi * rt * dr) * p["L"])
    loss_z = float(np.sum(n / g["tau_z"] * 2 * np.pi * rt * dr) * p["L"])

    return dict(
        u=dict(u), p=p, P=P, dphi=dphi, g=g, lam=lam, run=r, q2d=q2d, rc_em=em.rc, dz_em=em.dz,
        coils=coils, P_coil=P_coil, P_abs=r["P_abs"], P_leak=np.asarray(d["P_leak"]).tolist(),
        P_port=np.asarray(d["P_port"]).tolist(), same_freq=p["f1"] == p["f2"],
        rt=rt, pA=r["pA"], w=r["w"], S=S, n=n, rb=rb, rw=rw,
        n_c=r["n_c"], n_e=r["n_e"], mean_w=mean_w, std_w=std_w,
        nonuni=float((n_w.max() - n_w.min()) / (n_w.max() + n_w.min())),
        n_peak=float(n.max()), r_peak=float(rt[np.argmax(n)]),
        wall_frac=1 - loss_z / gen, conv=r["conv"][-1], elapsed=time.time() - t0,
    )


def response_matrix(res, dP=25.0):
    """동작점에서 전도도를 고정하고 J = d(n_c, n_e)/d(P1, P2) [m^-3/W]를 차분으로 계산."""
    p, g, lam, dphi = res["p"], res["g"], res["lam"], res["dphi"]
    em, sols = res["run"]["em"], res["run"]["drive"]["sols"]
    P0 = np.array(res["P"])
    rb, rw = res["rb"], res["rw"]

    def dens(Pv):
        d = M.drive(em, p, None, g["nu_m"], tuple(Pv), dphi, sols=sols)
        if d is None:
            raise SimError("응답행렬 계산 중 전력 조합을 만들 수 없는 점이 나왔습니다 (동일 주파수 위상 문제).")
        pA_em = d["pA"] / (2 * np.pi * em.rc * em.dr)
        rt, _, _, _, n = M.transport(pA_em, em.rc, p, g, lam)
        return np.array([M.region_avg(rt, n, 0, rb), M.region_avg(rt, n, rb, rw)])

    J = np.zeros((2, 2))
    for k in range(2):
        e = np.zeros(2)
        e[k] = dP
        if P0[k] >= dP:
            J[:, k] = (dens(P0 + e) - dens(P0 - e)) / (2 * dP)
        else:
            J[:, k] = (dens(P0 + e) - dens(P0)) / dP
    return J


def reach_range(J, P0, Pmax):
    """평균 밀도 (n_c+n_e)/2를 동작점 값으로 고정하고 0 <= P_k <= Pmax에서 n_e/n_c 범위."""
    nbar = 0.5 * (J[0] + J[1])
    target = float(nbar @ np.asarray(P0))
    pts = []
    for P2 in np.linspace(0, Pmax, 401):
        P1 = (target - nbar[1] * P2) / nbar[0]
        if -1e-9 <= P1 <= Pmax + 1e-9:
            nc, ne = J @ np.array([P1, P2])
            pts.append((P1, P2, ne / nc))
    if not pts:
        return None
    lo = min(pts, key=lambda x: x[2])
    hi = max(pts, key=lambda x: x[2])
    return dict(target=target, lo=lo, hi=hi, cone=(J[1, 0] / J[0, 0], J[1, 1] / J[0, 1]))


def sweep_share(u, n_steps=11, progress=None):
    """총전력 P1+P2 고정, 외부(전원 2) 비중 0→1 스윕 (각 점 자기일관 계산)."""
    total = u["P1"] + u["P2"]
    out = []
    for i, s in enumerate(np.linspace(0, 1, n_steps)):
        ui = dict(u, P1=total * (1 - s), P2=total * s)
        try:
            res = simulate(ui)
            out.append(dict(share=float(s), n_c=res["n_c"], n_e=res["n_e"], mean=res["mean_w"],
                            rt=res["rt"], n=res["n"], ok=True))
        except SimError:
            out.append(dict(share=float(s), ok=False))
        if progress:
            progress(i + 1, n_steps)
    return out


# ============================================================== 요약 문자열
def fmt_c(z):
    return f"{z.real:.3f} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):.2f}"


def summary_text(res, J=None, reach=None):
    g, p, P = res["g"], res["p"], res["P"]
    L = []
    L.append("■ 조건")
    fr = (f"동일 주파수 {p['f1']/1e6:g} MHz, 위상차 {math.degrees(res['dphi']):g}°" if res["same_freq"]
          else f"이중 주파수 {p['f1']/1e6:g} MHz (전원 1) + {p['f2']/1e6:g} MHz (전원 2)")
    L.append(f"  P1 = {P[0]:.0f} W, P2 = {P[1]:.0f} W, {fr}")
    L.append(f"  Ar {p['p_mTorr']:g} mTorr, R = {p['R']*100:g} cm, L = {p['L']*100:g} cm, 웨이퍼 반경 {p['r_w']*100:g} cm")
    tr = dict(TRANSPORTS)[p["transport"]]
    L.append(f"  λ_ε = {res['lam']*100:.1f} cm ({dict(LAM_MODES)[res['u']['lam_mode']]}),  수송 계수: {tr}")
    L.append("■ 전역 파라미터")
    L.append(f"  T_e = {g['Te']:.2f} eV, E_T = {g['ET']:.1f} eV, u_B = {g['uB']:.0f} m/s")
    L.append(f"  D_a = {g['Da']:.1f} m²/s, τ_z = {g['tau_z']*1e6:.0f} µs, L_D = {g['LD']*100:.1f} cm (L_D/R = {g['LD']/p['R']:.2f})")
    L.append("■ 회로")
    for c in res["coils"]:
        Z = c["Z"]
        L.append(f"  [{c['f']/1e6:g} MHz] Z11 = {fmt_c(Z[0,0])} Ω, Z22 = {fmt_c(Z[1,1])} Ω, Z12 = {fmt_c(Z[0,1])} Ω")
        L.append(f"            코일 전류 |I1| = {c['I_abs'][0]:.2f} A, |I2| = {c['I_abs'][1]:.2f} A")
    if res["same_freq"]:
        L.append(f"  포트 전력 P1 = {res['P_port'][0]:.0f} W, P2 = {res['P_port'][1]:.0f} W")
    else:
        L.append(f"  상대 전원 쪽 누설 전력: 전원 1 쪽 {res['P_leak'][0]:.3f} W, 전원 2 쪽 {res['P_leak'][1]:.3f} W")
    L.append(f"  플라즈마 흡수 {res['P_abs']:.0f} W, 코일 구리 손실 {res['P_coil']:.1f} W, 효율 {res['P_abs']/sum(P)*100:.1f}%")
    L.append("■ 전자 밀도 (z 평균)")
    L.append(f"  중앙 n_c (0–{res['rb']*100:.1f} cm) = {res['n_c']:.3e} m⁻³")
    L.append(f"  외곽 n_e ({res['rb']*100:.1f}–{res['rw']*100:.0f} cm) = {res['n_e']:.3e} m⁻³,  n_e/n_c = {res['n_e']/res['n_c']:.3f}")
    L.append(f"  웨이퍼 평균 {res['mean_w']:.3e} m⁻³, 불균일도 σ/평균 = {res['std_w']/res['mean_w']*100:.1f}%, "
             f"(max−min)/(max+min) = {res['nonuni']*100:.1f}%")
    L.append(f"  최대 {res['n_peak']:.3e} m⁻³ (r = {res['r_peak']*100:.1f} cm),  옆벽 손실 비중 {res['wall_frac']*100:.0f}%")
    L.append(f"  자기일관 반복 마지막 변화 {res['conv']*100:.3f}%,  계산 시간 {res['elapsed']:.1f} s")
    if J is not None:
        Jn = J / J.sum(axis=0, keepdims=True)
        s = np.linalg.svd(Jn, compute_uv=False)
        L.append("■ 응답행렬 J = d(n_c, n_e)/d(P1, P2)  [10¹⁴ m⁻³/W]  (전도도 고정, ±25 W 차분)")
        L.append(f"  [[{J[0,0]/1e14:.2f}, {J[0,1]/1e14:.2f}], [{J[1,0]/1e14:.2f}, {J[1,1]/1e14:.2f}]]")
        L.append(f"  간섭률 χ1 = J21/J11 = {J[1,0]/J[0,0]*100:.0f}%,  χ2 = J12/J22 = {J[0,1]/J[1,1]*100:.0f}%,  "
                 f"cond(J, 열 정규화) = {s[0]/s[-1]:.2f}")
        if reach:
            L.append(f"  양의 전력으로 갈 수 있는 n_e/n_c 원뿔: [{reach['cone'][0]:.3f}, {reach['cone'][1]:.3f}]")
            L.append(f"  평균 밀도 고정 + 0–{res['u']['Pmax']:.0f} W: n_e/n_c = {reach['lo'][2]:.3f} "
                     f"(P1 {reach['lo'][0]:.0f} W, P2 {reach['lo'][1]:.0f} W) ~ {reach['hi'][2]:.3f} "
                     f"(P1 {reach['hi'][0]:.0f} W, P2 {reach['hi'][1]:.0f} W)")
    return "\n".join(L)


# ============================================================== 그림 (Pillow로 직접 그림)
BG = (255, 255, 255)
INK = (40, 40, 48)
MUTED = (120, 120, 130)
GRID = (230, 230, 236)
C_ABS = (230, 120, 20)
C_ION = (140, 70, 190)
C_DEN = (30, 100, 200)
C_PREV = (150, 150, 150)
C_COIL1 = (220, 60, 60)
C_COIL2 = (20, 150, 110)
REG_C = (225, 236, 250)
REG_E = (252, 236, 222)

_FONT_CACHE = {}


def get_font(size, bold=False):
    key = (size, bold)
    if key not in _FONT_CACHE:
        names = (["malgunbd.ttf", "NanumGothicBold.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Bold.ttc"] if bold else
                 ["malgun.ttf", "NanumGothic.ttf", "AppleSDGothicNeo.ttc", "NotoSansCJK-Regular.ttc"])
        f = None
        for nm in names:
            try:
                f = ImageFont.truetype(nm, size)
                break
            except OSError:
                continue
        if f is None:
            try:
                f = ImageFont.load_default(size)
            except TypeError:
                f = ImageFont.load_default()
        _FONT_CACHE[key] = f
    return _FONT_CACHE[key]


def _cmap(anchors):
    xs = np.linspace(0, 1, len(anchors))
    t = np.linspace(0, 1, 256)
    a = np.array(anchors, float)
    return np.stack([np.interp(t, xs, a[:, c]) for c in range(3)], axis=1).astype(np.uint8)


CMAP_HOT = _cmap([(0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66), (245, 125, 21),
                  (250, 193, 39), (252, 255, 164)])
CMAP_DEN = _cmap([(68, 1, 84), (65, 68, 135), (42, 120, 142), (34, 168, 132), (122, 209, 81), (253, 231, 37)])


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= n:
            break
    t = math.ceil(lo / step - 1e-9) * step
    out = []
    while t <= hi + 1e-9 * step:
        out.append(round(t, 10))
        t += step
    return out


def tick_label(v):
    if abs(v) < 1e-12:
        return "0"
    return f"{v:g}"


class Fig:
    """초표본(2배)으로 그린 뒤 축소해 부드러운 선을 얻는 간단한 캔버스."""

    def __init__(self, W, H, ss=2, k=1.0):
        # W, H: 기준 좌표계 크기. k: 전체 배율(글자 포함), ss: 초표본 배율
        self.W, self.H, self.ss, self.k = max(1, int(W * k)), max(1, int(H * k)), ss, k
        self.img = Image.new("RGB", (int(round(W * k * ss)), int(round(H * k * ss))), BG)
        self.d = ImageDraw.Draw(self.img)

    def s(self, v):
        return int(round(v * self.ss * self.k))

    def text(self, xy, s, size=12, fill=INK, anchor="la", bold=False):
        self.d.text((self.s(xy[0]), self.s(xy[1])), s, font=get_font(self.s(size), bold), fill=fill, anchor=anchor)

    def line(self, pts, fill=INK, width=1.0, dash=None):
        P = [(self.s(x), self.s(y)) for x, y in pts]
        wd = max(1, self.s(width))
        if not dash:
            self.d.line(P, fill=fill, width=wd, joint="curve")
            return
        on, off = self.s(dash[0]), self.s(dash[1])
        draw, left = True, on
        for (x0, y0), (x1, y1) in zip(P, P[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            pos = 0.0
            while pos < seg:
                step = min(left, seg - pos)
                if draw:
                    a, b = pos / seg, (pos + step) / seg
                    self.d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
                                fill=fill, width=wd)
                pos += step
                left -= step
                if left <= 1e-9:
                    draw = not draw
                    left = on if draw else off

    def rect(self, box, fill=None, outline=None, width=1.0):
        x0, y0, x1, y1 = box
        self.d.rectangle([self.s(x0), self.s(y0), self.s(x1), self.s(y1)], fill=fill, outline=outline,
                         width=max(1, self.s(width)) if outline else 0)

    def circle(self, c, r, fill=None, outline=None, width=1.0):
        x, y = c
        self.d.ellipse([self.s(x - r), self.s(y - r), self.s(x + r), self.s(y + r)], fill=fill, outline=outline,
                       width=max(1, self.s(width)) if outline else 0)

    def paste(self, im, box):
        x0, y0, x1, y1 = [self.s(v) for v in box]
        self.img.paste(im.resize((x1 - x0, y1 - y0), Image.BILINEAR), (x0, y0))

    def finish(self):
        return self.img.resize((self.W, self.H), Image.LANCZOS)


class Axes:
    def __init__(self, fig, box, xlim, ylim):
        self.f, self.box, self.xlim, self.ylim = fig, box, xlim, ylim

    def X(self, x):
        x0, _, x1, _ = self.box
        return x0 + (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (x1 - x0)

    def Y(self, y):
        _, y0, _, y1 = self.box
        return y1 - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (y1 - y0)

    def frame(self, title=None, xlabel=None, ylabel=None, xticks=None, yticks=None, grid=True):
        f, (x0, y0, x1, y1) = self.f, self.box
        xt = xticks if xticks is not None else nice_ticks(*self.xlim)
        yt = yticks if yticks is not None else nice_ticks(*self.ylim)
        if grid:
            for t in yt:
                if self.ylim[0] <= t <= self.ylim[1]:
                    f.line([(x0, self.Y(t)), (x1, self.Y(t))], fill=GRID)
        for t in xt:
            if self.xlim[0] - 1e-9 <= t <= self.xlim[1] + 1e-9:
                f.line([(self.X(t), y1), (self.X(t), y1 + 4)], fill=MUTED)
                f.text((self.X(t), y1 + 7), tick_label(t), 11, MUTED, "mt")
        for t in yt:
            if self.ylim[0] - 1e-9 <= t <= self.ylim[1] + 1e-9:
                f.line([(x0 - 4, self.Y(t)), (x0, self.Y(t))], fill=MUTED)
                f.text((x0 - 7, self.Y(t)), tick_label(t), 11, MUTED, "rm")
        f.line([(x0, y0), (x0, y1), (x1, y1)], fill=MUTED)
        tw = 0.0
        if title:
            f.text((x0, y0 - 12), title, 13, INK, "ls", bold=True)
            tw = get_font(f.s(13), True).getlength(title) / (f.ss * f.k)
        if xlabel:
            f.text(((x0 + x1) / 2, y1 + 24), xlabel, 11, MUTED, "mt")
        if ylabel:                                   # 세로축 단위는 제목 옆에 (눈금 숫자와 겹치지 않게)
            f.text((x0 + tw + 10, y0 - 12), f"세로축: {ylabel}", 11, MUTED, "ls")

    def plot(self, x, y, color, width=2.0, dash=None):
        pts = [(self.X(a), self.Y(b)) for a, b in zip(x, y)]
        self.f.line(pts, fill=color, width=width, dash=dash)

    def vspan(self, a, b, color):
        self.f.rect((self.X(a), self.box[1], self.X(b), self.box[3]), fill=color)

    def vline(self, x, color=MUTED, dash=(4, 3)):
        self.f.line([(self.X(x), self.box[1]), (self.X(x), self.box[3])], fill=color, dash=dash)


def legend(fig, x, y, items, size=11):
    for i, (label, color, dash) in enumerate(items):
        yy = y + i * 18
        fig.line([(x, yy), (x + 22, yy)], fill=color, width=2.5, dash=dash)
        fig.text((x + 28, yy), label, size, INK, "lm")


def colorbar(fig, box, cmap, ticks, labels, title):
    x0, y0, x1, y1 = box
    grad = np.repeat(cmap[::-1][:, None, :], 8, axis=1)
    fig.paste(Image.fromarray(grad, "RGB"), box)
    fig.rect(box, outline=MUTED)
    for t, lab in zip(ticks, labels):
        yy = y1 - t * (y1 - y0)
        fig.line([(x1, yy), (x1 + 3, yy)], fill=MUTED)
        fig.text((x1 + 6, yy), lab, 10, MUTED, "lm")
    fig.text((x0, y0 - 6), title, 10, MUTED, "ls")


def chamber_map(fig, box, arr_rz, R, L, cmap, vmin, vmax, log, p, title, cbar_title, rb, rw):
    """arr_rz: (Nr, Nz) 값, r = 0..R 균등, depth = 0..L 균등. 좌우 대칭으로 펼쳐 그림."""
    x0, y0, x1, y1 = box
    full = np.concatenate([arr_rz[::-1], arr_rz], axis=0).T          # (Nz, 2Nr), 위 = 창
    if log:
        v = np.log10(np.clip(full, vmin, None))
        t = (v - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
    else:
        t = (full - vmin) / (vmax - vmin)
    idx = np.clip((t * 255).round(), 0, 255).astype(np.uint8)
    fig.paste(Image.fromarray(cmap[idx], "RGB"), box)
    ax = Axes(fig, box, (-R * 100, R * 100), (L * 100, 0))
    # 경계선: 중앙/외곽 경계, 웨이퍼
    for s in (-1, 1):
        ax.vline(s * rb * 100, color=(255, 255, 255), dash=(3, 4))
    fig.rect((ax.X(-rw * 100), y1 - 5, ax.X(rw * 100), y1), fill=(200, 200, 205))
    # 유전체 창과 코일
    fig.rect((x0, y0 - 6, x1, y0 - 1), fill=(170, 205, 235))
    for turns, col in ((p["inner_turns"], C_COIL1), (p["outer_turns"], C_COIL2)):
        for a in turns:
            for s in (-1, 1):
                fig.circle((ax.X(s * a * 100), y0 - 15), 4.5, fill=col)
    fig.rect(box, outline=MUTED)
    xt = nice_ticks(-R * 100, R * 100, 8)
    for tk in xt:
        fig.line([(ax.X(tk), y1), (ax.X(tk), y1 + 4)], fill=MUTED)
        fig.text((ax.X(tk), y1 + 7), tick_label(tk), 11, MUTED, "mt")
    for tk in nice_ticks(0, L * 100, 3):
        fig.line([(x0 - 4, ax.Y(tk)), (x0, ax.Y(tk))], fill=MUTED)
        fig.text((x0 - 7, ax.Y(tk)), tick_label(tk), 11, MUTED, "rm")
    fig.text((x0, y0 - 26), title, 13, INK, "ls", bold=True)
    fig.text(((x0 + x1) / 2, y1 + 24), "r [cm]", 11, MUTED, "mt")
    fig.text((x0 - 34, (y0 + y1) / 2), "깊이", 11, MUTED, "mm")
    fig.text((x0 - 34, (y0 + y1) / 2 + 14), "[cm]", 10, MUTED, "mm")
    cb = (x1 + 14, y0, x1 + 26, y1)
    if log:
        decs = list(range(math.ceil(math.log10(vmin) - 1e-9), math.floor(math.log10(vmax) + 1e-9) + 1))
        ticks = [(dk - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin)) for dk in decs]
        labels = [f"{10.0**dk:g}" for dk in decs]
    else:
        tv = nice_ticks(vmin, vmax, 4)
        ticks = [(v - vmin) / (vmax - vmin) for v in tv]
        labels = [tick_label(v) for v in tv]
    colorbar(fig, cb, cmap, ticks, labels, cbar_title)


def axial_shape(hL, nz=80):
    """축 방향 가정 분포: 포물선 + 위·아래 가장자리 h_L (중심 = 1). z 평균 = h_L + 2(1-h_L)/3."""
    z = (np.arange(nz) + 0.5) / nz
    return hL + (1 - hL) * (1 - (2 * z - 1) ** 2)


def nice_top(v):
    """v 이상인 가장 작은 '깔끔한' 눈금 값."""
    t = nice_ticks(0, v, 5)
    step = t[1] - t[0] if len(t) > 1 else v
    return math.ceil(v / step - 1e-9) * step


def render(res, prev=None, scale=1.0):
    p, g = res["p"], res["g"]
    R, L = p["R"], p["L"]
    W, H = 1400, 900
    fig = Fig(W, H, k=scale)
    sx = sy = 1.0

    def B(x0, y0, x1, y1):
        return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)

    P = res["P"]
    if res["same_freq"]:
        hdr = f"P1 = {P[0]:.0f} W, P2 = {P[1]:.0f} W  ·  {p['f1']/1e6:g} MHz 동일, 위상차 {math.degrees(res['dphi']):g}°"
    else:
        hdr = f"P1 = {P[0]:.0f} W @ {p['f1']/1e6:g} MHz,  P2 = {P[1]:.0f} W @ {p['f2']/1e6:g} MHz"
    hdr += (f"  ·  Ar {p['p_mTorr']:g} mTorr  ·  λ_ε = {res['lam']*100:.1f} cm  ·  "
            f"수송: {'Godyak 정합' if p['transport'] == 'godyak' else '상수 이동도'}")
    fig.text((24 * sx, 22 * sy), hdr, 15, INK, "lm", bold=True)

    # ---- (A) 흡수 전력 밀도 2D
    q = res["q2d"] / 1e6                                       # W/cm^3
    dz = res["dz_em"]
    nzf = max(q.shape[1], int(round(L / dz)))
    qa = np.zeros((q.shape[0], nzf))
    qa[:, : q.shape[1]] = q[:, :nzf]
    vmax = float(q.max())
    boxA = B(80, 105, 610, 330)
    exag = ((boxA[3] - boxA[1]) / (L * 100)) / ((boxA[2] - boxA[0]) / (2 * R * 100))
    chamber_map(fig, boxA, qa, R, L, CMAP_HOT, vmax * 1e-3, vmax, True, p,
                f"흡수 전력 밀도 p(r,z) — 회로 모델 계산 (세로 ×{exag:.1f})", "W/cm³", res["rb"], res["rw"])

    # ---- (B) 전자 밀도 2D (반경 계산 × 축 방향 가정)
    shape = axial_shape(g["hL"])
    fz = g["hL"] + 2 * (1 - g["hL"]) / 3
    n2 = res["n"][:, None] * shape[None, :] / fz / 1e17
    boxB = B(770, 105, 1300, 330)
    chamber_map(fig, boxB, n2, R, L, CMAP_DEN, 0.0, float(n2.max()), False, p,
                "전자 밀도 n(r,z) — 반경: 계산 / 축 방향: h_L 가정", "10^17 m^-3", res["rb"], res["rw"])
    fig.text((boxA[0], boxA[3] + 44 * sy), "● 내부 코일 턴", 11, C_COIL1, "lm")
    fig.text((boxA[0] + 110 * sx, boxA[3] + 44 * sy), "● 외부 코일 턴", 11, C_COIL2, "lm")
    fig.text((boxA[0] + 220 * sx, boxA[3] + 44 * sy), "흰 점선: 중앙/외곽 경계 r_b   회색 막대: 웨이퍼", 11, MUTED, "lm")

    rt = res["rt"] * 100
    # ---- (C) 정규화 반경 분포
    boxC = B(80, 450, 610, 820)
    axC = Axes(fig, boxC, (0, R * 100), (0, 1.08))
    axC.vspan(0, res["rb"] * 100, REG_C)
    axC.vspan(res["rb"] * 100, res["rw"] * 100, REG_E)
    axC.frame("반경 분포 (각자 최대값 = 1)", "r [cm]", "상대값", yticks=[0, 0.25, 0.5, 0.75, 1.0])
    axC.plot(rt, res["pA"] / res["pA"].max(), C_ABS, 2.0, dash=(6, 4))
    axC.plot(rt, res["w"] / res["w"].max(), C_ION, 2.2)
    axC.plot(rt, res["n"] / res["n"].max(), C_DEN, 2.8)
    for turns, col in ((p["inner_turns"], C_COIL1), (p["outer_turns"], C_COIL2)):
        for a in turns:
            if a <= R:
                xx = axC.X(a * 100)
                fig.d.polygon([(fig.s(xx - 5), fig.s(boxC[1] - 1)), (fig.s(xx + 5), fig.s(boxC[1] - 1)),
                               (fig.s(xx), fig.s(boxC[1] + 8))], fill=col)
    legend(fig, boxC[2] - 190 * sx, boxC[1] + 18 * sy,
           [("흡수 전력 p_A(r)", C_ABS, (6, 4)), ("이온화 S(r) ∝ w(r)", C_ION, None), ("전자 밀도 n(r)", C_DEN, None)])

    # ---- (D) 절대 밀도
    boxD = B(770, 450, 1300, 820)
    nmax = float(res["n"].max())
    if prev is not None:
        nmax = max(nmax, float(prev["n"].max()))
    ymax = nice_top(nmax / 1e17 * 1.08)
    axD = Axes(fig, boxD, (0, R * 100), (0, ymax))
    axD.vspan(0, res["rb"] * 100, REG_C)
    axD.vspan(res["rb"] * 100, res["rw"] * 100, REG_E)
    axD.frame("z 평균 전자 밀도 n(r)", "r [cm]", "10^17 m^-3")
    if prev is not None:
        axD.plot(prev["rt"] * 100, prev["n"] / 1e17, C_PREV, 2.0, dash=(6, 4))
    axD.plot(rt, res["n"] / 1e17, C_DEN, 2.8)
    for a, b, val, lab in ((0, res["rb"], res["n_c"], "n_c"), (res["rb"], res["rw"], res["n_e"], "n_e")):
        axD.plot([a * 100, b * 100], [val / 1e17] * 2, INK, 1.6, dash=(2, 3))
        fig.text((axD.X((a + b) * 50), axD.Y(val / 1e17) - 6), f"{lab} = {val/1e17:.2f}", 11, INK, "ms")
    info = [f"n_e / n_c = {res['n_e']/res['n_c']:.3f}",
            f"웨이퍼 평균 = {res['mean_w']/1e17:.2f}",
            f"불균일도 σ/평균 = {res['std_w']/res['mean_w']*100:.1f}%",
            f"흡수 {res['P_abs']:.0f} W / 투입 {sum(P):.0f} W"]
    bx = boxD[2] - 200 * sx
    fig.rect((bx - 8, boxD[1] + 6, boxD[2] - 6, boxD[1] + 14 + 18 * len(info)), fill=(255, 255, 255), outline=GRID)
    for i, s in enumerate(info):
        fig.text((bx, boxD[1] + 20 + 18 * i), s, 11, INK, "lm")
    items = [("현재 계산", C_DEN, None)]
    if prev is not None:
        items.append(("이전 계산", C_PREV, (6, 4)))
    legend(fig, boxD[0] + 14 * sx, boxD[3] - 18 * sy * len(items) + 4, items)
    fig.text((boxC[0], H - 24 * sy), "파란 배경: 중앙 영역(0–r_b)   주황 배경: 외곽 영역(r_b–웨이퍼 끝)   삼각형: 코일 턴 위치",
             11, MUTED, "lm")
    return fig.finish()


def render_sweep(sw, u, scale=1.0):
    W, H = 1300, 620
    fig = Fig(W, H, k=scale)
    total = u["P1"] + u["P2"]
    ok = [s for s in sw if s["ok"]]
    fig.text((24, 22), f"전력 배분 스윕: P1 + P2 = {total:.0f} W 고정, 전원 2(외부) 비중 0 → 1", 15, INK, "lm", bold=True)
    if not ok:
        fig.text((24, 60), "계산 가능한 점이 없습니다.", 13, INK)
        return fig.finish()
    R = ok[0]["rt"][-1] * 100 + 0.5 * (ok[0]["rt"][1] - ok[0]["rt"][0]) * 100
    nmax = max(s["n"].max() for s in ok) / 1e17
    ax = Axes(fig, (80, 80, 600, 560), (0, R), (0, nice_top(nmax * 1.05)))
    ax.frame("반경 밀도 분포 n(r)", "r [cm]", "10^17 m^-3")
    for s in ok:
        c = tuple(int(v) for v in CMAP_DEN[int(s["share"] * 230)])
        ax.plot(s["rt"] * 100, s["n"] / 1e17, c, 2.0)
    colorbar(fig, (615, 80, 627, 560), CMAP_DEN[:231], [0, 0.5, 1], ["0", "0.5", "1"], "P2 비중")

    sh = [s["share"] for s in ok]
    nc = [s["n_c"] / 1e17 for s in ok]
    ne = [s["n_e"] / 1e17 for s in ok]
    rat = [s["n_e"] / s["n_c"] for s in ok]
    top = nice_top(max(max(nc), max(ne)) * 1.1)
    a1 = Axes(fig, (760, 80, 1260, 300), (0, 1), (0, top))
    a1.frame("영역 평균 밀도", None, "10^17 m^-3", xticks=[0, 0.25, 0.5, 0.75, 1])
    a1.plot(sh, nc, C_COIL1, 2.4)
    a1.plot(sh, ne, C_COIL2, 2.4)
    legend(fig, 780, 100, [("중앙 n_c", C_COIL1, None), ("외곽 n_e", C_COIL2, None)])
    lo, hi = min(rat), max(rat)
    pad = max(0.05, 0.1 * (hi - lo))
    a2 = Axes(fig, (760, 360, 1260, 560), (0, 1), (max(0, lo - pad), hi + pad))
    a2.frame("외곽/중앙 밀도비 n_e/n_c", "전원 2 비중 P2/(P1+P2)", None, xticks=[0, 0.25, 0.5, 0.75, 1])
    if a2.ylim[0] < 1 < a2.ylim[1]:
        a2.f.line([(a2.box[0], a2.Y(1)), (a2.box[2], a2.Y(1))], fill=MUTED, dash=(4, 3))
    a2.plot(sh, rat, INK, 2.4)
    fig.text((1276, 22), f"밀도비 범위 {lo:.3f} – {hi:.3f}  (이 스윕에서 평균 밀도는 고정되지 않음)", 12, MUTED, "rm")
    return fig.finish()


# ============================================================== 저장
def save_outputs(res, stem, J=None, reach=None):
    os.makedirs(os.path.dirname(os.path.abspath(stem)) or ".", exist_ok=True)
    render(res, scale=1.2).save(stem + ".png")
    with open(stem + "_profile.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["r_cm", "p_A_W_per_m2", "w_W_per_m2", "S_m-3_s-1", "n_m-3"])
        for row in zip(res["rt"] * 100, res["pA"], res["w"], res["S"], res["n"]):
            wr.writerow([f"{row[0]:.4f}"] + [f"{v:.6e}" for v in row[1:]])
    with open(stem + "_power2d.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        depth = (np.arange(res["q2d"].shape[1]) + 0.5) * res["dz_em"] * 100
        wr.writerow(["r_cm \\ depth_cm"] + [f"{d:.3f}" for d in depth])
        for rr, row in zip(res["rc_em"] * 100, res["q2d"]):
            wr.writerow([f"{rr:.3f}"] + [f"{v:.5e}" for v in row])
    summ = dict(
        inputs=res["u"], Te_eV=res["g"]["Te"], ET_eV=res["g"]["ET"], Da_m2s=res["g"]["Da"], tau_z_s=res["g"]["tau_z"],
        LD_m=res["g"]["LD"], lam_eps_m=res["lam"], P_abs_W=res["P_abs"], P_coil_W=res["P_coil"],
        P_leak_W=res["P_leak"], n_c=res["n_c"], n_e=res["n_e"], ratio=res["n_e"] / res["n_c"],
        wafer_mean=res["mean_w"], wafer_sigma_over_mean=res["std_w"] / res["mean_w"], nonuniformity=res["nonuni"],
        n_peak=res["n_peak"], r_peak_m=res["r_peak"], wall_loss_fraction=res["wall_frac"],
        coils=[dict(f_Hz=c["f"], I_abs_A=c["I_abs"], Zeff_ohm=[[str(np.round(c["Z"][i, j], 4)) for j in range(2)]
                                                              for i in range(2)]) for c in res["coils"]],
    )
    if J is not None:
        summ["J_m-3_per_W"] = J.tolist()
        if reach:
            summ["reach"] = dict(cone=list(reach["cone"]), ratio_min=reach["lo"][2], ratio_max=reach["hi"][2],
                                 P_at_min=list(reach["lo"][:2]), P_at_max=list(reach["hi"][:2]))
    with open(stem + "_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summ, fh, ensure_ascii=False, indent=1, default=float)
    with open(stem + "_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(summary_text(res, J, reach))
    return [stem + s for s in (".png", "_profile.csv", "_power2d.csv", "_summary.json", "_summary.txt")]


# ============================================================== GUI
def run_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    try:
        from PIL import ImageTk
    except ImportError:
        ImageTk = None

    def to_photo(im):
        if ImageTk is not None:
            return ImageTk.PhotoImage(im)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        import base64
        return tk.PhotoImage(data=base64.b64encode(buf.getvalue()))

    if sys.platform == "win32":                 # 고해상도 화면에서 흐리지 않게
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    root = tk.Tk()
    dpi_k = root.winfo_fpixels("1i") / 96.0
    root.title("이중 안테나 ICP 전자 밀도 분포 시뮬레이터")
    sw_, sh_ = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{min(int(1680 * dpi_k), sw_ - 40)}x{min(int(1000 * dpi_k), sh_ - int(90 * dpi_k))}+10+10")
    style = ttk.Style()
    try:
        style.theme_use("vista")
    except tk.TclError:
        pass
    UI_FONT = ("Malgun Gothic", 9)
    style.configure(".", font=UI_FONT)
    style.configure("Head.TLabel", font=("Malgun Gothic", 11, "bold"))
    style.configure("Run.TButton", font=("Malgun Gothic", 10, "bold"))

    state = dict(res=None, prev=None, J=None, reach=None, busy=False, photo=None, resize_job=None)
    q = queue.Queue()

    # ---------------- 왼쪽: 입력
    left_outer = ttk.Frame(root)
    left_outer.pack(side="left", fill="y")
    cnv = tk.Canvas(left_outer, width=int(345 * dpi_k), highlightthickness=0)
    sb = ttk.Scrollbar(left_outer, orient="vertical", command=cnv.yview)
    left = ttk.Frame(cnv, padding=(10, 8))
    left.bind("<Configure>", lambda e: cnv.configure(scrollregion=cnv.bbox("all")))
    cnv.create_window((0, 0), window=left, anchor="nw")
    cnv.configure(yscrollcommand=sb.set)
    cnv.pack(side="left", fill="y")
    sb.pack(side="left", fill="y")
    cnv.bind_all("<MouseWheel>", lambda e: cnv.yview_scroll(int(-e.delta / 120), "units")
                 if str(e.widget).startswith(str(left_outer)) else None)

    ttk.Label(left, text="입력 조건", style="Head.TLabel").pack(anchor="w", pady=(0, 4))
    V = {}

    def group(title, rows):
        lf = ttk.LabelFrame(left, text=title, padding=(8, 4))
        lf.pack(fill="x", pady=4)
        for key, label, unit in rows:
            fr = ttk.Frame(lf)
            fr.pack(fill="x", pady=1)
            ttk.Label(fr, text=label, width=19).pack(side="left")
            var = tk.StringVar(value=str(DEFAULTS[key]))
            ent = ttk.Entry(fr, textvariable=var, width=10)
            ent.pack(side="left")
            ent.bind("<Return>", lambda e: start_sim())
            ttk.Label(fr, text=unit, foreground="#777").pack(side="left", padx=4)
            V[key] = var
        return lf

    group("RF 전원", [("P1", "전원 1 (내부 코일)", "W"), ("P2", "전원 2 (외부 코일)", "W"),
                    ("f1", "전원 1 주파수", "MHz"), ("f2", "전원 2 주파수", "MHz"),
                    ("phase", "위상차 (동일 주파수)", "°"), ("Pmax", "전원 최대 출력", "W")])
    pf = ttk.Frame(left)
    pf.pack(fill="x")

    def preset(f1, f2):
        V["f1"].set(str(f1))
        V["f2"].set(str(f2))
        V["phase"].set("0")
    ttk.Button(pf, text="이중 주파수 2 + 13.56", command=lambda: preset(2.0, 13.56)).pack(side="left", expand=True, fill="x")
    ttk.Button(pf, text="동일 13.56", command=lambda: preset(13.56, 13.56)).pack(side="left", expand=True, fill="x")

    group("가스 (Ar)", [("p_mTorr", "압력", "mTorr"), ("Tg", "가스 온도", "K")])
    group("챔버 · 코일 형상", [("R", "챔버 반경", "cm"), ("L", "플라즈마 높이", "cm"), ("r_w", "웨이퍼 반경", "cm"),
                          ("h", "코일–플라즈마 거리", "cm"), ("inner", "내부 코일 턴 반경", "cm"),
                          ("outer", "외부 코일 턴 반경", "cm"), ("rho", "도체 반경", "mm")])
    ttk.Label(left, text="턴 반경은 쉼표로 구분 (예: 4, 6)", foreground="#777").pack(anchor="w")

    mf = ttk.LabelFrame(left, text="모델 옵션", padding=(8, 4))
    mf.pack(fill="x", pady=4)
    ttk.Label(mf, text="전자 에너지 완화 길이 λ_ε").pack(anchor="w")
    lam_var = tk.StringVar(value=dict(LAM_MODES)[DEFAULTS["lam_mode"]])
    lam_cb = ttk.Combobox(mf, textvariable=lam_var, values=[b for _, b in LAM_MODES], state="readonly", width=30)
    lam_cb.pack(anchor="w")
    fr = ttk.Frame(mf)
    fr.pack(fill="x", pady=2)
    ttk.Label(fr, text="직접 입력 값", width=19).pack(side="left")
    V["lam_cm"] = tk.StringVar(value=str(DEFAULTS["lam_cm"]))
    lam_ent = ttk.Entry(fr, textvariable=V["lam_cm"], width=10)
    lam_ent.pack(side="left")
    ttk.Label(fr, text="cm", foreground="#777").pack(side="left", padx=4)
    ttk.Label(mf, text="확산 계수 D_a, τ_z").pack(anchor="w", pady=(4, 0))
    tr_var = tk.StringVar(value=dict(TRANSPORTS)[DEFAULTS["transport"]])
    ttk.Combobox(mf, textvariable=tr_var, values=[b for _, b in TRANSPORTS], state="readonly", width=30).pack(anchor="w")
    fr = ttk.Frame(mf)
    fr.pack(fill="x", pady=2)
    ttk.Label(fr, text="자기일관 반복 횟수", width=19).pack(side="left")
    V["n_iter"] = tk.StringVar(value=str(DEFAULTS["n_iter"]))
    ttk.Entry(fr, textvariable=V["n_iter"], width=10).pack(side="left")

    def lam_state(*_):
        lam_ent.configure(state="normal" if lam_var.get() == dict(LAM_MODES)["custom"] else "disabled")
    lam_cb.bind("<<ComboboxSelected>>", lam_state)
    lam_state()

    overlay = tk.BooleanVar(value=True)
    ttk.Checkbutton(left, text="이전 계산 결과를 점선으로 겹쳐 보기", variable=overlay,
                    command=lambda: redraw()).pack(anchor="w", pady=(6, 2))
    bf = ttk.Frame(left)
    bf.pack(fill="x", pady=4)
    b_run = ttk.Button(bf, text="▶ 계산 실행", style="Run.TButton", command=lambda: start_sim())
    b_run.pack(fill="x", ipady=4)
    b_J = ttk.Button(bf, text="응답행렬 J · 도달 범위", command=lambda: start_J())
    b_J.pack(fill="x", pady=(4, 0))
    b_sw = ttk.Button(bf, text="전력 배분 스윕 (총전력 고정)", command=lambda: start_sweep())
    b_sw.pack(fill="x", pady=(4, 0))
    b_save = ttk.Button(bf, text="결과 저장 (PNG · CSV · JSON)", command=lambda: save())
    b_save.pack(fill="x", pady=(4, 0))
    ttk.Button(bf, text="기준값으로 되돌리기", command=lambda: reset()).pack(fill="x", pady=(4, 0))
    status = tk.StringVar(value="조건을 넣고 [계산 실행]을 누르세요. (1회 약 2–5초)")
    ttk.Label(left, textvariable=status, wraplength=int(310 * dpi_k), foreground="#335").pack(anchor="w", pady=6)

    # ---------------- 오른쪽: 그림 + 요약
    right = ttk.Frame(root)
    right.pack(side="left", fill="both", expand=True)
    pw = ttk.PanedWindow(right, orient="vertical")
    pw.pack(fill="both", expand=True)
    fig_canvas = tk.Canvas(pw, bg="white", highlightthickness=0)
    txt_fr = ttk.Frame(pw)
    pw.add(fig_canvas, weight=4)
    pw.add(txt_fr, weight=1)
    txt = tk.Text(txt_fr, height=10, wrap="none", font=("Malgun Gothic", 9), relief="flat", padx=8, pady=6)
    ysb = ttk.Scrollbar(txt_fr, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=ysb.set)
    ysb.pack(side="right", fill="y")
    txt.pack(fill="both", expand=True)

    def collect():
        u = {}
        try:
            for k, var in V.items():
                if k in ("inner", "outer"):
                    u[k] = var.get()
                else:
                    u[k] = float(var.get())
        except ValueError:
            raise SimError(f"'{k}' 입력값이 숫자가 아닙니다: {var.get()}")
        u["n_iter"] = max(1, int(u["n_iter"]))
        u["lam_mode"] = {b: a for a, b in LAM_MODES}[lam_var.get()]
        u["transport"] = {b: a for a, b in TRANSPORTS}[tr_var.get()]
        return u

    def set_busy(b, msg=None):
        state["busy"] = b
        for w in (b_run, b_J, b_sw, b_save):
            w.configure(state="disabled" if b else "normal")
        if msg:
            status.set(msg)

    def worker(kind, fn):
        def go():
            try:
                q.put(("ok", kind, fn()))
            except SimError as e:
                q.put(("err", kind, str(e)))
            except Exception as e:  # noqa: BLE001
                import traceback
                q.put(("err", kind, f"예상하지 못한 오류: {e}\n\n{traceback.format_exc()}"))
        threading.Thread(target=go, daemon=True).start()

    def poll():
        try:
            while True:
                item = q.get_nowait()
                if item[0] == "progress":
                    status.set(item[1])
                    continue
                kind_ok, kind, val = item
                set_busy(False)
                if kind_ok == "err":
                    status.set("오류")
                    messagebox.showerror("계산할 수 없음", val)
                elif kind == "sim":
                    if state["res"] is not None:
                        state["prev"] = state["res"]
                    state["res"], state["J"], state["reach"] = val, None, None
                    status.set(f"계산 완료 ({val['elapsed']:.1f} s).")
                    redraw()
                elif kind == "J":
                    state["J"], state["reach"] = val
                    status.set("응답행렬 계산 완료. 아래 요약 끝에 결과가 있습니다.")
                    show_text()
                    txt.see("end")
                elif kind == "sweep":
                    sw, u = val
                    show_sweep(sw, u)
                    status.set("전력 배분 스윕 완료.")
                if SELFTEST:
                    root.after(800, lambda k=kind: selftest_step(k))
        except queue.Empty:
            pass
        root.after(80, poll)

    # 개발용 자가 점검: 환경변수 ICP_SIM_SELFTEST=<폴더> 이면 계산 → J → 스윕을 자동 실행하고 창을 캡처한 뒤 종료
    SELFTEST = os.environ.get("ICP_SIM_SELFTEST")

    def selftest_step(kind):
        from PIL import ImageGrab
        root.update()
        for i, w in enumerate([root] + [t for t in root.winfo_children() if isinstance(t, tk.Toplevel)]):
            x, y = w.winfo_rootx(), w.winfo_rooty()
            ImageGrab.grab((x, y, x + w.winfo_width(), y + w.winfo_height()), all_screens=True).save(
                os.path.join(SELFTEST, f"gui_{kind}_{i}.png"))
        if kind == "sim" and state["prev"] is None:
            V["P1"].set("900")
            V["P2"].set("100")
            start_sim()
        elif kind == "sim":
            start_J()
        elif kind == "J":
            start_sweep()
        else:
            root.destroy()

    def start_sim():
        if state["busy"]:
            return
        try:
            u = collect()
            build_params(u)
        except SimError as e:
            messagebox.showerror("입력 오류", str(e))
            return
        set_busy(True, "계산 중… (회로 → 흡수 → 에너지 수송 → 확산, 자기일관 반복)")
        worker("sim", lambda: simulate(u))

    def start_J():
        if state["busy"]:
            return
        if state["res"] is None:
            messagebox.showinfo("안내", "먼저 [계산 실행]으로 동작점을 계산하세요.")
            return
        res = state["res"]
        try:
            Pmax = float(V["Pmax"].get())
        except ValueError:
            Pmax = 1000.0
        res["u"]["Pmax"] = Pmax
        set_busy(True, "응답행렬 계산 중… (현재 동작점, 전도도 고정)")

        def job():
            J = response_matrix(res)
            return J, reach_range(J, res["P"], Pmax)
        worker("J", job)

    def start_sweep():
        if state["busy"]:
            return
        try:
            u = collect()
            build_params(u)
        except SimError as e:
            messagebox.showerror("입력 오류", str(e))
            return
        set_busy(True, "스윕 계산 중… 0/11")

        def job():
            return sweep_share(u, 11, lambda i, n: q.put(("progress", f"스윕 계산 중… {i}/{n}"))), u
        worker("sweep", job)

    def show_text():
        txt.configure(state="normal")
        txt.delete("1.0", "end")
        txt.insert("1.0", summary_text(state["res"], state["J"], state["reach"]))
        txt.configure(state="disabled")

    def redraw():
        res = state["res"]
        if res is None:
            return
        Wc, Hc = max(fig_canvas.winfo_width(), 700), max(fig_canvas.winfo_height(), 450)
        sc = min(Wc / 1400, Hc / 900)
        prev = state["prev"] if overlay.get() else None
        im = render(res, prev, scale=sc)
        state["photo"] = to_photo(im)
        fig_canvas.delete("all")
        fig_canvas.create_image(Wc // 2, Hc // 2, image=state["photo"], anchor="center")
        show_text()

    def on_resize(_e):
        if state["resize_job"]:
            root.after_cancel(state["resize_job"])
        state["resize_job"] = root.after(250, redraw)
    fig_canvas.bind("<Configure>", on_resize)

    def show_sweep(sw, u):
        top = tk.Toplevel(root)
        top.title("전력 배분 스윕")
        im = render_sweep(sw, u, scale=min(1.6, (root.winfo_screenwidth() - 80) / 1300,
                                         (root.winfo_screenheight() - 200) / 620))
        ph = to_photo(im)
        lab = ttk.Label(top, image=ph)
        lab.image = ph
        lab.pack()

        def save_sw():
            fn = filedialog.asksaveasfilename(parent=top, defaultextension=".png", initialfile="sweep.png",
                                              initialdir=os.path.join(HERE, "sim_results"),
                                              filetypes=[("PNG", "*.png")])
            if fn:
                im.save(fn)
                with open(os.path.splitext(fn)[0] + ".csv", "w", newline="", encoding="utf-8-sig") as fh:
                    wr = csv.writer(fh)
                    wr.writerow(["P2_share", "P1_W", "P2_W", "n_c", "n_e", "n_e/n_c", "wafer_mean"])
                    tot = u["P1"] + u["P2"]
                    for s in sw:
                        if s["ok"]:
                            wr.writerow([s["share"], tot * (1 - s["share"]), tot * s["share"], s["n_c"], s["n_e"],
                                         s["n_e"] / s["n_c"], s["mean"]])
                status.set(f"스윕 저장: {fn}")
        ttk.Button(top, text="스윕 그림 · CSV 저장", command=save_sw).pack(pady=4)

    def save():
        if state["res"] is None:
            messagebox.showinfo("안내", "저장할 결과가 없습니다. 먼저 계산하세요.")
            return
        os.makedirs(os.path.join(HERE, "sim_results"), exist_ok=True)
        P = state["res"]["P"]
        fn = filedialog.asksaveasfilename(defaultextension=".png", initialdir=os.path.join(HERE, "sim_results"),
                                          initialfile=f"P1_{P[0]:.0f}W_P2_{P[1]:.0f}W.png",
                                          filetypes=[("PNG", "*.png")])
        if not fn:
            return
        files = save_outputs(state["res"], os.path.splitext(fn)[0], state["J"], state["reach"])
        status.set("저장 완료:\n" + "\n".join(os.path.basename(f) for f in files))

    def reset():
        for k, var in V.items():
            var.set(str(DEFAULTS[k]))
        lam_var.set(dict(LAM_MODES)[DEFAULTS["lam_mode"]])
        tr_var.set(dict(TRANSPORTS)[DEFAULTS["transport"]])
        lam_state()

    root.after(80, poll)
    root.after(300, start_sim)
    root.mainloop()


# ============================================================== 명령줄
def run_cli(argv):
    ap = argparse.ArgumentParser(description="이중 안테나 ICP 전자 밀도 분포 시뮬레이터 (인자 없이 실행하면 GUI)")
    ap.add_argument("--P1", type=float, default=DEFAULTS["P1"], help="전원 1(내부 코일) 전력 [W]")
    ap.add_argument("--P2", type=float, default=DEFAULTS["P2"], help="전원 2(외부 코일) 전력 [W]")
    ap.add_argument("--f1", type=float, default=DEFAULTS["f1"], help="전원 1 주파수 [MHz]")
    ap.add_argument("--f2", type=float, default=DEFAULTS["f2"], help="전원 2 주파수 [MHz]")
    ap.add_argument("--phase", type=float, default=DEFAULTS["phase"], help="위상차 [deg] (동일 주파수일 때)")
    ap.add_argument("--pressure", type=float, default=DEFAULTS["p_mTorr"], help="Ar 압력 [mTorr]")
    ap.add_argument("--Tg", type=float, default=DEFAULTS["Tg"], help="가스 온도 [K]")
    ap.add_argument("--R", type=float, default=DEFAULTS["R"], help="챔버 반경 [cm]")
    ap.add_argument("--L", type=float, default=DEFAULTS["L"], help="플라즈마 높이 [cm]")
    ap.add_argument("--rw", type=float, default=DEFAULTS["r_w"], help="웨이퍼 반경 [cm]")
    ap.add_argument("--h", type=float, default=DEFAULTS["h"], help="코일–플라즈마 거리 [cm]")
    ap.add_argument("--inner", default=DEFAULTS["inner"], help="내부 코일 턴 반경 [cm], 예 '4,6'")
    ap.add_argument("--outer", default=DEFAULTS["outer"], help="외부 코일 턴 반경 [cm], 예 '14,16'")
    ap.add_argument("--rho", type=float, default=DEFAULTS["rho"], help="도체 반경 [mm]")
    ap.add_argument("--lam", default="tail", help="λ_ε: tail | bulk | local | 숫자[cm]")
    ap.add_argument("--transport", choices=["constant", "godyak"], default="constant", help="D_a·τ_z 모델")
    ap.add_argument("--iter", type=int, default=DEFAULTS["n_iter"], help="자기일관 반복 횟수")
    ap.add_argument("--J", action="store_true", help="응답행렬 J와 도달 가능 밀도비도 계산")
    ap.add_argument("--Pmax", type=float, default=DEFAULTS["Pmax"], help="전원 최대 출력 [W] (도달 범위용)")
    ap.add_argument("--sweep", action="store_true", help="총전력 고정 전력 배분 스윕 그림도 저장 (--out 필요)")
    ap.add_argument("--out", default=None, help="결과 파일 접두어 (예: sim_results/run1). 없으면 화면 출력만")
    a = ap.parse_args(argv)
    lam_mode, lam_cm = (a.lam, DEFAULTS["lam_cm"]) if a.lam in ("tail", "bulk", "local") else ("custom", float(a.lam))
    u = dict(P1=a.P1, P2=a.P2, f1=a.f1, f2=a.f2, phase=a.phase, Pmax=a.Pmax, p_mTorr=a.pressure, Tg=a.Tg,
             R=a.R, L=a.L, r_w=a.rw, h=a.h, inner=a.inner, outer=a.outer, rho=a.rho,
             lam_mode=lam_mode, lam_cm=lam_cm, transport=a.transport, n_iter=a.iter)
    try:
        res = simulate(u)
        J = reach = None
        if a.J:
            J = response_matrix(res)
            reach = reach_range(J, res["P"], a.Pmax)
    except SimError as e:
        print("계산할 수 없음:", e)
        return 1
    print(summary_text(res, J, reach))
    if a.out:
        files = save_outputs(res, a.out, J, reach)
        if a.sweep:
            sw = sweep_share(u, 11, lambda i, n: print(f"  스윕 {i}/{n}", end="\r"))
            render_sweep(sw, u).save(a.out + "_sweep.png")
            files.append(a.out + "_sweep.png")
        print("\n저장:", *files, sep="\n  ")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    if len(sys.argv) > 1:
        sys.exit(run_cli(sys.argv[1:]))
    run_gui()

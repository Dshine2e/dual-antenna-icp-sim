"""
이중 안테나 ICP 독립 밀도 제어 — 통합 물리 모델
==================================================
코일 형상 → 인덕턴스 → (코일 + 플라즈마 링) 회로 → 흡수 전력 분포
→ 전역 모델(Te, E_T, D_a, tau_z, lambda_eps) → 전자 에너지 수송 → 양극성 확산 → n(r)
→ 응답행렬 J = d(n_c, n_e)/d(P1, P2)

numpy만 사용 (scipy 불필요: 타원적분은 AGM으로 직접 계산).
실행:  python icp_unified_model.py
"""
import json
import numpy as np

# ---------------------------------------------------------------- 물리 상수
MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
QE = 1.602176634e-19
ME = 9.1093837015e-31
KB = 1.380649e-23
AMU = 1.66053906660e-27
M_AR = 39.948 * AMU
RHO_CU = 1.72e-8            # 구리 비저항 [ohm m]

# ---------------------------------------------------------------- 기준 조건
BASE = dict(
    R=0.20, L=0.10, r_w=0.15, h=0.025,
    inner_turns=[0.04, 0.06], outer_turns=[0.14, 0.16], rho_wire=3e-3,
    p_mTorr=10.0, Tg=300.0,
    f1=13.56e6, f2=13.56e6,
    Nr_em=40, Nz_em=20, zmax_em=0.06,
    Nr_tr=400,
    transport="constant",   # "constant": 상수 이동도 D_a, tau_z = L/(2 h_L u_B)  (문서 기준 계산)
                            # "godyak"  : D_a, tau_z를 전역 모델의 Godyak h_R, h_L과 맞춘 값 (의심점 #4·#5 보정)
)


# ================================================================ 1단계: 인덕턴스
def ellipKE(m):
    """완전 타원적분 K(m), E(m) — m = k^2 (scipy.special.ellipk 와 같은 '매개변수' 규약)."""
    m = np.asarray(m, dtype=float)
    a = np.ones_like(m)
    b = np.sqrt(1.0 - m)
    c = np.sqrt(m)
    s = 0.5 * c**2          # sum 2^(n-1) c_n^2, n = 0 항
    pw = 0.5
    for _ in range(40):
        a, b, c = 0.5 * (a + b), np.sqrt(a * b), 0.5 * (a - b)
        pw *= 2.0
        s = s + pw * c**2
    K = np.pi / (2.0 * a)
    return K, K * (1.0 - s)


def mutual_loops(a, b, d):
    """동축 원형 필라멘트 두 개(반경 a, b, 축 방향 거리 d)의 상호 인덕턴스 [H] (Maxwell 공식)."""
    m = 4.0 * a * b / ((a + b) ** 2 + d**2)
    K, E = ellipKE(m)
    k = np.sqrt(m)
    return MU0 * np.sqrt(a * b) * ((2.0 / k - k) * K - (2.0 / k) * E)


def self_loop(a, gmd):
    """원형 고리의 자기 인덕턴스 [H]. gmd = 단면의 기하평균거리 (고주파 원형 도선: gmd = rho)."""
    return MU0 * a * (np.log(8.0 * a / gmd) - 2.0)


def neumann_numeric(a, b, d, n=4000):
    """검증용: Neumann 이중적분을 직접 수치적분 (대칭성으로 1중 적분)."""
    phi = (np.arange(n) + 0.5) * 2 * np.pi / n
    integrand = a * b * np.cos(phi) / np.sqrt(a * a + b * b + d * d - 2 * a * b * np.cos(phi))
    return MU0 / (4 * np.pi) * 2 * np.pi * integrand.sum() * 2 * np.pi / n


def coil_inductances(p):
    t1, t2, rho = np.array(p["inner_turns"]), np.array(p["outer_turns"]), p["rho_wire"]

    def coil_L(t):
        Lc = 0.0
        for i, a in enumerate(t):
            for j, b in enumerate(t):
                Lc += self_loop(a, rho) if i == j else mutual_loops(a, b, 0.0)
        return float(Lc)

    L1, L2 = coil_L(t1), coil_L(t2)
    M12 = float(sum(mutual_loops(a, b, 0.0) for a in t1 for b in t2))
    return L1, L2, M12, M12 / np.sqrt(L1 * L2)


# ================================================================ 4단계: 전역 모델 (먼저 필요)
def rates_Ar(Te):
    """Ar 전자 충돌 속도계수 [m^3/s] — Lieberman & Lichtenberg 2판 표 3.3 (Gudmundsson 근사식)."""
    lnT = np.log(Te)
    Kiz = 2.34e-14 * Te**0.59 * np.exp(-17.44 / Te)
    Kex = 2.48e-14 * Te**0.33 * np.exp(-12.78 / Te)
    Kel = 2.336e-14 * Te**1.609 * np.exp(0.0618 * lnT**2 - 0.1171 * lnT**3)
    return Kiz, Kex, Kel


def global_params(p):
    ng = p["p_mTorr"] * 1e-3 * 133.322 / (KB * p["Tg"])
    lam_i = 1.0 / (ng * 1.0e-18)                       # 이온-중성 평균자유행로 (sigma_i ~ 1e-18 m^2)
    R, L = p["R"], p["L"]
    hL = 0.86 / np.sqrt(3.0 + L / (2 * lam_i))
    hR = 0.80 / np.sqrt(4.0 + R / lam_i)
    A_eff = 2 * np.pi * R**2 * hL + 2 * np.pi * R * L * hR
    V = np.pi * R**2 * L
    d_eff = V / A_eff

    # 입자 균형:  ng Kiz(Te) = uB(Te)/d_eff  →  Te (이분법)
    f = lambda T: ng * rates_Ar(T)[0] * d_eff - np.sqrt(QE * T / M_AR)
    lo, hi = 0.5, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        (lo, hi) = (lo, mid) if f(lo) * f(mid) <= 0 else (mid, hi)
    Te = 0.5 * (lo + hi)
    Kiz, Kex, Kel = rates_Ar(Te)
    uB = np.sqrt(QE * Te / M_AR)

    Ec = 15.76 + (Kex / Kiz) * 12.14 + (Kel / Kiz) * 3 * ME / M_AR * Te
    Ei = 0.5 * Te + Te * np.log(np.sqrt(M_AR / (2 * np.pi * ME)))
    ET = Ec + 2 * Te + Ei

    Ti = KB * p["Tg"] / QE
    vi = np.sqrt(8 * KB * p["Tg"] / (np.pi * M_AR))
    Da_const = QE * (Te + Ti) * lam_i / (M_AR * vi)          # 상수 이동도 (ion 열속도 기준)
    tau_z_const = L / (2 * hL * uB)                          # h_L(중심 밀도 기준)을 z 평균 밀도에 그대로 적용
    # Godyak 정합: (1) 균일 생성 + Bohm 경계인 순수 반경 확산의 벽/중심 밀도비 1/(1 + u_B R/(2D))가 h_R과
    # 같아지는 D,  (2) 축 방향 분포를 '포물선 + 가장자리 h_L'로 보고 z 평균/중심 비 f_z = h_L + 2(1-h_L)/3 반영
    Da_god = uB * R / (2.0 * (1.0 / hR - 1.0))
    f_z = hL + 2.0 * (1.0 - hL) / 3.0
    if p.get("transport", "constant") == "godyak":
        Da, tau_z = Da_god, f_z * tau_z_const
    else:
        Da, tau_z = Da_const, tau_z_const

    nu_m = ng * Kel
    ve = np.sqrt(8 * QE * Te / (np.pi * ME))
    lam_e = ve / nu_m
    delta = 2 * ME / M_AR + (Kex * 12.14 + Kiz * 15.76) / (Kel * 1.5 * Te)
    lam_eps = lam_e / np.sqrt(3 * delta)                  # 벌크 전자 기준 (상한)
    # 이온화 담당 꼬리 전자(~15 eV) 기준 (하한): sigma_m ~ 1.5e-19, sigma_inel ~ 1.0e-20 m^2 (근사값, LXCat 확인 필요)
    lam_m15, lam_in15 = 1 / (ng * 1.5e-19), 1 / (ng * 1.0e-20)
    lam_eps_tail = np.sqrt(lam_m15 * lam_in15 / 3)

    return dict(ng=ng, lam_i=lam_i, hL=hL, hR=hR, A_eff=A_eff, V=V, d_eff=d_eff, Te=Te, uB=uB,
                Kiz=Kiz, Kex=Kex, Kel=Kel, Ec=Ec, Ei=Ei, ET=ET, Da=Da, tau_z=tau_z,
                LD=np.sqrt(Da * tau_z), nu_m=nu_m, lam_e=lam_e, delta=delta, lam_eps=lam_eps, lam_eps_tail=lam_eps_tail,
                Da_const=Da_const, Da_god=Da_god, tau_z_const=tau_z_const, f_z=f_z,
                wall_frac_global=2 * np.pi * R * L * hR / A_eff)


# ================================================================ 2·3단계: 코일 + 플라즈마 링 회로
class EMModel:
    """코일 턴 4개 + 플라즈마 링 Nr x Nz 개를 모두 동축 필라멘트로 보고 임피던스 행렬을 푼다."""

    def __init__(self, p):
        self.p = p
        R, h = p["R"], p["h"]
        self.dr = R / p["Nr_em"]
        self.dz = min(p["zmax_em"], p["L"]) / p["Nz_em"]     # 표피층 계산 영역은 챔버 높이를 넘지 않음
        rc = (np.arange(p["Nr_em"]) + 0.5) * self.dr
        zc = h + (np.arange(p["Nz_em"]) + 0.5) * self.dz
        self.rc = rc
        RR, ZZ = np.meshgrid(rc, zc, indexing="ij")
        self.r_p, self.z_p = RR.ravel(), ZZ.ravel()          # 플라즈마 링
        self.r_c = np.array(p["inner_turns"] + p["outer_turns"])
        self.z_c = np.zeros_like(self.r_c)
        self.S = np.zeros((len(self.r_c), 2))                # 턴 → 코일 연결행렬
        self.S[: len(p["inner_turns"]), 0] = 1
        self.S[len(p["inner_turns"]):, 1] = 1
        r_all = np.concatenate([self.r_c, self.r_p])
        z_all = np.concatenate([self.z_c, self.z_p])
        A, B = np.meshgrid(r_all, r_all, indexing="ij")
        Z1, Z2 = np.meshgrid(z_all, z_all, indexing="ij")
        with np.errstate(divide="ignore", invalid="ignore"):
            M = mutual_loops(A, B, Z1 - Z2)
        nc = len(self.r_c)
        gmd_p = 0.2235 * (self.dr + self.dz)
        diag = np.concatenate([self_loop(self.r_c, p["rho_wire"]), self_loop(self.r_p, gmd_p)])
        M[np.diag_indices_from(M)] = diag
        self.M = M
        self.nc = nc

    def solve(self, f, n_of_r, nu_m):
        """주파수 f, 반경 밀도 분포 n(r_em)에서 코일 유효 임피던스와 링별 흡수 '전력/전류^2' 반환."""
        w = 2 * np.pi * f
        nc = self.nc
        n_ring = np.repeat(n_of_r, self.p["Nz_em"])
        sigma = n_ring * QE**2 / (ME * (nu_m + 1j * w))
        Zring = 2 * np.pi * self.r_p / (sigma * self.dr * self.dz)          # R_p + j w L_e (전자 관성)
        dCu = np.sqrt(2 * RHO_CU / (w * MU0))
        Rturn = self.r_c * RHO_CU / (self.p["rho_wire"] * dCu)
        Z = 1j * w * self.M.astype(complex)
        Z[np.arange(nc), np.arange(nc)] += Rturn
        Z[nc + np.arange(len(Zring)), nc + np.arange(len(Zring))] += Zring
        Zcc, Zcp, Zpc, Zpp = Z[:nc, :nc], Z[:nc, nc:], Z[nc:, :nc], Z[nc:, nc:]
        X = np.linalg.solve(Zpp, Zpc)                   # I_p = -X I_c
        Zred = Zcc - Zcp @ X                            # Kron 축약 (턴 단위)
        Zeff = self.S.T @ Zred @ self.S                 # 코일 단위 2x2
        # 링 전류 (코일 전류 단위벡터별)
        Ip_unit = -X @ self.S                           # (Nring, 2)
        Rp_ring = Zring.real
        Rcoil = self.S.T @ np.diag(Rturn) @ self.S
        return dict(Zeff=Zeff, Ip_unit=Ip_unit, Rp_ring=Rp_ring, Rcoil=np.diag(Rcoil), w=w)

    def deposition(self, sol, I):
        """코일 전류 벡터 I (복소, 2개) → 반경 셀별 흡수 전력 [W] (z 방향 합)."""
        Ip = sol["Ip_unit"] @ I
        Pring = 0.5 * sol["Rp_ring"] * np.abs(Ip) ** 2
        return Pring.reshape(self.p["Nr_em"], self.p["Nz_em"]).sum(axis=1)


def tune_ext(sols, p):
    """각 코일 루프의 정합기: 자기 주파수에서 직렬 C로 리액턴스 상쇄, 공액 정합 소스저항 Rs = Re Z_kk."""
    f = (p["f1"], p["f2"])
    ext = []
    for k in range(2):
        Zkk = sols[f[k]]["Zeff"][k, k]
        wk = 2 * np.pi * f[k]
        ext.append(dict(Rs=Zkk.real, C=1.0 / (wk * Zkk.imag)))
    return ext


def drive_same_freq(em, sols, f, P_set, dphi):
    """동일 주파수: 정합기가 각 포트의 '능동 임피던스'에 맞춰져 코일 전류 (|I1|, |I2|e^{j dphi})를
    원하는 값으로 만든다고 본다.  포트 전력 P_k = 1/2 Re(V_k I_k*),  V = Zeff I."""
    Z = sols[f]["Zeff"]
    R11, R22 = Z[0, 0].real, Z[1, 1].real
    R12, X12 = Z[0, 1].real, Z[0, 1].imag
    c1 = R12 * np.cos(dphi) - X12 * np.sin(dphi)
    c2 = R12 * np.cos(dphi) + X12 * np.sin(dphi)
    # P1 = 1/2 x (R11 x + c1 y),  P2 = 1/2 y (R22 y + c2 x),  y = t x
    if P_set[1] == 0:
        x, y = np.sqrt(2 * P_set[0] / R11), 0.0
    elif P_set[0] == 0:
        x, y = 0.0, np.sqrt(2 * P_set[1] / R22)
    else:
        ts = np.logspace(-3, 3, 600001)
        P1t = R11 + c1 * ts
        P2t = ts * (R22 * ts + c2)
        ok = (P1t > 0) & (P2t > 0)
        if not ok.any():
            return None
        target = P_set[1] / P_set[0]
        err = np.where(ok, np.abs(np.log(np.where(ok, P2t / np.where(P1t > 0, P1t, 1), 1) / target)), np.inf)
        i = int(np.argmin(err))
        if not np.isfinite(err[i]) or err[i] > 1e-3:
            return None
        t = ts[i]
        x = np.sqrt(2 * P_set[0] / (R11 + c1 * t))
        y = t * x
    I = np.array([x, y * np.exp(1j * dphi)])
    P_port = 0.5 * np.real(np.conj(I) * (Z @ I))
    return dict(I=[(f, I)], P_port=P_port, pA=em.deposition(sols[f], I), P_leak=np.zeros(2))


def drive_dual_freq(em, sols, p, P_set):
    """이중 주파수: 전원 k는 f_k 에서만 전압을 낸다. 다른 코일 루프는 f_k 에서 비공진(정합 C가 f_l 기준)이라
    유도 전류가 작다. 다른 루프의 소스저항으로 새는 전력도 계산."""
    f = (p["f1"], p["f2"])
    ext = tune_ext(sols, p)
    out = dict(I=[], P_port=np.zeros(2), pA=np.zeros(p["Nr_em"]), P_leak=np.zeros(2))
    for k in range(2):
        fk = f[k]
        wk = 2 * np.pi * fk
        Zt = sols[fk]["Zeff"].astype(complex).copy()
        for l in range(2):
            Zt[l, l] += ext[l]["Rs"] - 1j / (wk * ext[l]["C"])
        V = np.zeros(2, complex)
        V[k] = 1.0
        I = np.linalg.solve(Zt, V)
        Pp = 0.5 * np.real(np.conj(I) * (sols[fk]["Zeff"] @ I))
        s = np.sqrt(P_set[k] / Pp.sum()) if P_set[k] > 0 else 0.0     # 전원 k가 플라즈마+코일에 넣는 총전력 = P_k
        I = I * s
        l = 1 - k
        out["P_leak"][l] += 0.5 * ext[l]["Rs"] * abs(I[l]) ** 2
        out["P_port"][k] += P_set[k]
        out["I"].append((fk, I))
        out["pA"] += em.deposition(sols[fk], I)
    return out


def drive(em, p, n_of_r, nu_m, P_set, dphi=0.0, sols=None):
    f = (p["f1"], p["f2"])
    if sols is None:
        sols = {fk: em.solve(fk, n_of_r, nu_m) for fk in set(f)}
    d = drive_same_freq(em, sols, f[0], P_set, dphi) if f[0] == f[1] else drive_dual_freq(em, sols, p, P_set)
    if d is None:
        return None
    d["Zeff"] = {fk: sols[fk]["Zeff"] for fk in sols}
    d["Rcoil"] = {fk: sols[fk]["Rcoil"] for fk in sols}
    d["sols"] = sols
    return d


# ================================================================ 5단계: 반경 방향 수송
def fvm_radial(src, R, D, nu, robin_u=None):
    """-D (1/r)(r y')' + nu y = src,  y'(0)=0,  벽: -D y' = robin_u * y (None 이면 y'=0)."""
    N = len(src)
    dr = R / N
    rc = (np.arange(N) + 0.5) * dr
    rf = np.arange(N + 1) * dr
    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] += nu * rc[i] * dr
        if i > 0:
            A[i, i] += D * rf[i] / dr
            A[i, i - 1] -= D * rf[i] / dr
        if i < N - 1:
            A[i, i] += D * rf[i + 1] / dr
            A[i, i + 1] -= D * rf[i + 1] / dr
        elif robin_u is not None:
            A[i, i] += rf[N] * robin_u / (1 + robin_u * dr / (2 * D))
    return np.linalg.solve(A, src * rc * dr)


def transport(pA_em, rc_em, p, g, lam_eps=None):
    """흡수 전력 면밀도 p_A(r) [W/m^2] → 이온화 S(r) → 밀도 n(r)."""
    R, L = p["R"], p["L"]
    N = p["Nr_tr"]
    rt = (np.arange(N) + 0.5) * R / N
    pA = np.interp(rt, rc_em, pA_em)
    lam = g["lam_eps"] if lam_eps is None else lam_eps
    w = fvm_radial(pA, R, lam**2, 1.0, None) if lam > 0 else pA
    S = w / (QE * g["ET"] * L)
    n = fvm_radial(S, R, g["Da"], 1.0 / g["tau_z"], g["uB"])
    return rt, pA, w, S, n


def region_avg(r, y, a, b):
    m = (r >= a) & (r < b)
    return float(np.sum(y[m] * r[m]) / np.sum(r[m]))


# ================================================================ 통합 계산
def run(P, p=BASE, dphi=0.0, lam_eps=None, n_iter=12, verbose=False):
    """자기일관 계산: n(r) → 전도도 → 흡수 분포 → 이온화 → n(r) 반복."""
    g = global_params(p)
    lam = g["lam_eps_tail"] if lam_eps is None else lam_eps
    em = EMModel(p)
    n0 = sum(P) / (QE * g["uB"] * g["A_eff"] * g["ET"])
    n_em = np.full(p["Nr_em"], n0)
    hist = []
    for it in range(n_iter):
        d = drive(em, p, n_em, g["nu_m"], P, dphi)
        if d is None:
            return None
        pA_em = d["pA"] / (2 * np.pi * em.rc * em.dr)
        rt, pA, w, S, n = transport(pA_em, em.rc, p, g, lam)
        n_new = np.maximum(np.interp(em.rc, rt, n), 1e-3 * n0)
        hist.append(float(np.max(np.abs(n_new - n_em)) / np.max(n_em)))
        n_em = 0.5 * n_em + 0.5 * n_new
    rb, rw = p["r_w"] / np.sqrt(2), p["r_w"]
    return dict(g=g, em=em, drive=d, rt=rt, pA=pA, w=w, S=S, n=n, n0=n0, n_em=n_em, lam=lam, conv=hist,
                n_c=region_avg(rt, n, 0, rb), n_e=region_avg(rt, n, rb, rw), P_abs=float(d["pA"].sum()))


def regional_split(r, y, rb, R):
    """반경 분포 y(r)(면밀도)의 영역 1(0~rb), 2(rb~R) 적분 비율."""
    wts = y * r
    a = wts[r < rb].sum()
    b = wts[r >= rb].sum()
    return a / (a + b), b / (a + b)


def stage_matrices(p=BASE, dphi=0.0, lam_eps=None, P_op=(500.0, 500.0), dP=25.0):
    """동작점에서 자기일관 밀도를 구한 뒤 전도도를 고정하고, 전원별 기여를 단계별로 분리.
    G: 흡수 전력의 영역 비율,  H: 이온화의 영역 비율,  J: d(n_c, n_e)/dP [m^-3/W]."""
    base = run(P_op, p, dphi, lam_eps)
    g, em, lam = base["g"], base["em"], base["lam"]
    sols = base["drive"]["sols"]
    rb, R, rw = p["r_w"] / np.sqrt(2), p["R"], p["r_w"]

    def frozen(Pv):
        d = drive(em, p, None, g["nu_m"], Pv, dphi, sols=sols)
        pA_em = d["pA"] / (2 * np.pi * em.rc * em.dr)
        rt, pA, w, S, n = transport(pA_em, em.rc, p, g, lam)
        return rt, pA, w, n

    rt, pA0, w0, n0 = frozen(P_op)
    G, H, J = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))
    for k in range(2):
        Pp = list(P_op); Pp[k] += dP
        Pm = list(P_op); Pm[k] -= dP
        _, pA1, w1, n1 = frozen(tuple(Pp))
        _, pA2, w2, n2 = frozen(tuple(Pm))
        G[:, k] = regional_split(rt, pA1 - pA2, rb, R)
        H[:, k] = regional_split(rt, w1 - w2, rb, R)
        J[0, k] = (region_avg(rt, n1, 0, rb) - region_avg(rt, n2, 0, rb)) / (2 * dP)
        J[1, k] = (region_avg(rt, n1, rb, rw) - region_avg(rt, n2, rb, rw)) / (2 * dP)
    return dict(base=base, G=G, H=H, J=J)


def interference(Mx):
    """열 k = 전원 k. 목표 영역: 전원1→중앙, 전원2→외곽. 간섭률 = 타 영역 / 목표 영역."""
    return float(Mx[1, 0] / Mx[0, 0]), float(Mx[0, 1] / Mx[1, 1])


def cond_norm(Mx):
    """열(전원)별로 합이 1이 되게 정규화한 행렬의 2-노름 조건수."""
    Mn = Mx / Mx.sum(axis=0, keepdims=True)
    s = np.linalg.svd(Mn, compute_uv=False)
    return float(s[0] / s[-1])


# ================================================================ 6단계: 두 영역 축약
def two_region_from_physics(p, g):
    """두 영역(0~rb, rb~R) 계수를 D_a, u_B, 형상에서 직접 계산."""
    R, L = p["R"], p["L"]
    rb = p["r_w"] / np.sqrt(2)
    A1, A2 = np.pi * rb**2, np.pi * (R**2 - rb**2)
    rc1 = (2 / 3) * rb                                   # 원판 면적 중심 반경
    rc2 = (2 / 3) * (R**3 - rb**3) / (R**2 - rb**2)      # 고리 면적 중심 반경
    dR = rc2 - rc1
    Gx = g["Da"] * 2 * np.pi * rb * L / dR               # 교환 컨덕턴스 [m^3/s]
    V1, V2 = A1 * L, A2 * L
    k1, k2 = Gx / V1, Gx / V2
    # 벽 손실: 플럭스 = uB n(R) 2 pi R L, n(R) ≈ beta n2 (beta: 고리 내 선형 감소 가정 시 경계값/평균)
    beta_wall = 1.0 / (1 + g["uB"] * (R - rc2) / g["Da"])
    nu_w = g["uB"] * beta_wall * 2 * np.pi * R * L / V2
    tau1 = g["tau_z"]
    tau2 = 1.0 / (1.0 / g["tau_z"] + nu_w)
    return dict(rb=rb, A1=A1, A2=A2, dR=dR, Gx=Gx, k1=k1, k2=k2, tau1=tau1, tau2=tau2,
                beta_wall=beta_wall, nu_w=nu_w)


# ================================================================ 실행
def two_region_predict(tr, S1, S2):
    """두 영역 정상상태: (1/tau1 + k1) n1 - k1 n2 = S1,  -k2 n1 + (1/tau2 + k2) n2 = S2."""
    A = np.array([[1 / tr["tau1"] + tr["k1"], -tr["k1"]], [-tr["k2"], 1 / tr["tau2"] + tr["k2"]]])
    return np.linalg.solve(A, np.array([S1, S2]))


if __name__ == "__main__":
    p = dict(BASE)
    pd = dict(p, f1=2.0e6, f2=13.56e6)
    out = {}

    # ---------------- 1단계: 인덕턴스
    out["check_M"] = dict(a=0.05, b=0.15, d=0.03, maxwell=float(mutual_loops(0.05, 0.15, 0.03)),
                          neumann=float(neumann_numeric(0.05, 0.15, 0.03)))
    L1, L2, M12, km = coil_inductances(p)
    out["coil"] = dict(L1=L1, L2=L2, M12=M12, km=km,
                       wM_13=2 * np.pi * 13.56e6 * M12, wL1_13=2 * np.pi * 13.56e6 * L1, wL2_13=2 * np.pi * 13.56e6 * L2)

    # ---------------- 4단계: 전역 모델
    g = global_params(p)
    out["global"] = {k: float(v) for k, v in g.items()}

    # ---------------- 2·3단계: 기준 동작점 (동일 주파수, 동위상, 500 W + 500 W, lambda = 꼬리 추정)
    base = run((500.0, 500.0), p)
    d = base["drive"]
    Z = d["Zeff"][p["f1"]]
    I = d["I"][0][1]
    out["base_same"] = dict(
        Zeff=[[float(Z[i, j].real) for j in range(2)] for i in range(2)],
        Xeff=[[float(Z[i, j].imag) for j in range(2)] for i in range(2)],
        Rcoil=d["Rcoil"][p["f1"]].tolist(), I_abs=np.abs(I).tolist(), P_port=d["P_port"].tolist(),
        P_abs=base["P_abs"], n0_global=base["n0"], n_c=base["n_c"], n_e=base["n_e"], conv=base["conv"],
        lam=base["lam"])
    # 위상만 바꿨을 때 포트 전력 (전류 크기 고정)
    ph = []
    for deg in [0, 45, 90, 135, 180]:
        Iv = np.array([abs(I[0]), abs(I[1]) * np.exp(1j * np.deg2rad(deg))])
        Pp = 0.5 * np.real(np.conj(Iv) * (Z @ Iv))
        ph.append(dict(deg=deg, P1=float(Pp[0]), P2=float(Pp[1]), total=float(Pp.sum())))
    out["phase_power"] = ph

    # 입자 보존 검사 + 반경 분포 샘플
    rt, S, n = base["rt"], base["S"], base["n"]
    dr = p["R"] / p["Nr_tr"]
    gen = np.sum(S * 2 * np.pi * rt * dr) * p["L"]
    loss_z = np.sum(n / g["tau_z"] * 2 * np.pi * rt * dr) * p["L"]
    nR = n[-1] / (1 + g["uB"] * dr / (2 * g["Da"]))
    loss_w = g["uB"] * nR * 2 * np.pi * p["R"] * p["L"]
    out["particle_check"] = dict(gen=gen, loss_axial=loss_z, loss_wall=loss_w, ratio=(loss_z + loss_w) / gen)
    out["mean_density_chamber"] = float(np.sum(n * rt) / np.sum(rt))
    # 전력 보존 검사: 코일 포트 전력 합 = 플라즈마 흡수 + 코일 저항 손실
    Pcoil = 0.5 * float(np.sum(d["Rcoil"][p["f1"]] * np.abs(I) ** 2))
    out["power_check"] = dict(port=float(d["P_port"].sum()), plasma=base["P_abs"], coil=Pcoil)

    # ---------------- 이중 주파수 기준 동작점
    based = run((500.0, 500.0), pd)
    dd = based["drive"]
    out["base_dual"] = dict(
        Zeff_2MHz=[[str(np.round(dd["Zeff"][2.0e6][i, j], 3)) for j in range(2)] for i in range(2)],
        Zeff_13MHz=[[str(np.round(dd["Zeff"][13.56e6][i, j], 3)) for j in range(2)] for i in range(2)],
        P_leak=dd["P_leak"].tolist(), P_abs=based["P_abs"], n_c=based["n_c"], n_e=based["n_e"],
        I=[[float(abs(x)) for x in Ik] for _, Ik in dd["I"]])

    # ---------------- 단일 코일 흡수 분포 (그림용): 전원 하나만 켰을 때 p_A(r)
    prof = {}
    for name, pp in [("same", p), ("dual", pd)]:
        for k, Pv in [(0, (1000.0, 0.0)), (1, (0.0, 1000.0))]:
            r1 = run(Pv, pp)
            idx = np.linspace(0, p["Nr_tr"] - 1, 41).astype(int)
            prof[f"{name}_coil{k+1}"] = dict(r=r1["rt"][idx].tolist(), pA=r1["pA"][idx].tolist(),
                                            w=r1["w"][idx].tolist(), n=r1["n"][idx].tolist(),
                                            n_c=r1["n_c"], n_e=r1["n_e"])
    out["profiles"] = prof

    # ---------------- 단계별 행렬
    lam_t, lam_b = g["lam_eps_tail"], g["lam_eps"]
    cases = {
        "same_local": (p, 0.0, 0.0), "same_tail": (p, 0.0, lam_t), "same_bulk": (p, 0.0, lam_b),
        "dual_local": (pd, 0.0, 0.0), "dual_tail": (pd, 0.0, lam_t), "dual_bulk": (pd, 0.0, lam_b),
    }
    out["stages"] = {}
    for name, (pp, dphi, lam) in cases.items():
        sm = stage_matrices(pp, dphi, lam)
        out["stages"][name] = dict(lam=lam, G=sm["G"].tolist(), H=sm["H"].tolist(), J=sm["J"].tolist(),
                                   chi_G=interference(sm["G"]), chi_H=interference(sm["H"]),
                                   chi_J=interference(sm["J"]), cond_G=cond_norm(sm["G"]),
                                   cond_H=cond_norm(sm["H"]), cond_J=cond_norm(sm["J"]))

    # ---------------- lambda_eps 스윕 (이중 주파수)
    lsw = []
    for lam in [0.0, 0.02, 0.05, 0.10, 0.15, 0.21]:
        sm = stage_matrices(pd, 0.0, lam)
        lsw.append(dict(lam=lam, chi_J=interference(sm["J"]), cond_J=cond_norm(sm["J"]),
                        chi_H=interference(sm["H"])))
    out["sweep_lam"] = lsw

    # ---------------- 두 영역 축약 vs 전체 모델
    tr = two_region_from_physics(p, g)
    out["two_region"] = {k: float(v) for k, v in tr.items()}
    comp = []
    for name, (pp, Pv) in {"coil1_only": (pd, (1000.0, 0.0)), "coil2_only": (pd, (0.0, 1000.0)),
                           "half_half": (pd, (500.0, 500.0))}.items():
        r1 = run(Pv, pp)
        rb = tr["rb"]
        rt1, S1v = r1["rt"], r1["S"]
        dr1 = pp["R"] / pp["Nr_tr"]
        S1 = np.sum(S1v[rt1 < rb] * 2 * np.pi * rt1[rt1 < rb] * dr1) / tr["A1"]
        S2 = np.sum(S1v[rt1 >= rb] * 2 * np.pi * rt1[rt1 >= rb] * dr1) / tr["A2"]
        n12 = two_region_predict(tr, S1, S2)
        comp.append(dict(case=name, full_n1=region_avg(rt1, r1["n"], 0, rb), full_n2=region_avg(rt1, r1["n"], rb, pp["R"]),
                         two_n1=float(n12[0]), two_n2=float(n12[1])))
    out["two_region_compare"] = comp

    # ---------------- 총 1000 W 고정, 외부 비중 스윕 (이중 주파수, lambda 하한/상한)
    for tag, lam in [("tail", lam_t), ("bulk", lam_b)]:
        sw = []
        for s in np.linspace(0, 1, 11):
            r = run((1000 * (1 - s), 1000 * s), pd, lam_eps=lam)
            sw.append(dict(share=float(s), n_c=r["n_c"], n_e=r["n_e"], ratio=r["n_e"] / r["n_c"],
                           mean=0.5 * (r["n_c"] + r["n_e"])))
        out[f"sweep_share_{tag}"] = sw

    # ---------------- 평균 밀도 고정 시 도달 가능한 밀도비 (선형화 J, 0 <= P_k <= 1000 W)
    reach = {}
    for tag, lam in [("tail", lam_t), ("bulk", lam_b)]:
        J = np.array(out["stages"]["dual_" + tag]["J"])
        nbar = 0.5 * (J[0] + J[1])                  # 평균 밀도 = nbar . P
        target = float(nbar @ np.array([500.0, 500.0]))
        pts = []
        for P2 in np.linspace(0, 1000, 201):
            P1 = (target - nbar[1] * P2) / nbar[0]
            if 0 <= P1 <= 1000:
                nc, ne = J @ np.array([P1, P2])
                pts.append((float(P1), float(P2), float(ne / nc)))
        reach[tag] = dict(target_mean=target, ratio_min=min(x[2] for x in pts), ratio_max=max(x[2] for x in pts),
                          P_at_min=pts[int(np.argmin([x[2] for x in pts]))][:2],
                          P_at_max=pts[int(np.argmax([x[2] for x in pts]))][:2])
    out["reach"] = reach

    # ---------------- 압력 스윕
    psw = []
    for pm in [5.0, 10.0, 20.0, 50.0]:
        pp = dict(pd, p_mTorr=pm)
        gg = global_params(pp)
        sm_t = stage_matrices(pp, 0.0, gg["lam_eps_tail"])
        sm_b = stage_matrices(pp, 0.0, gg["lam_eps"])
        psw.append(dict(p_mTorr=pm, Te=gg["Te"], ET=gg["ET"], Da=gg["Da"], tau_z=gg["tau_z"], LD=gg["LD"],
                        lam_tail=gg["lam_eps_tail"], lam_bulk=gg["lam_eps"],
                        chi_J_tail=interference(sm_t["J"]), cond_J_tail=cond_norm(sm_t["J"]),
                        chi_J_bulk=interference(sm_b["J"]), cond_J_bulk=cond_norm(sm_b["J"])))
    out["sweep_pressure"] = psw

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        return o

    out = conv(out)
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("saved results.json")

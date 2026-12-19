import math


def calculate_cmc(current_lab, master_lab):
    """
    根据当前 Lab 和标准 Master Lab 计算 CMC(1:1) 色差
    """

    # =========================
    # 1. 读取 Lab
    # =========================
    L1, a1, b1 = current_lab
    L2, a2, b2 = master_lab

    # =========================
    # 2. 计算彩度 C
    # =========================
    C1 = math.sqrt(a1**2 + b1**2)
    C2 = math.sqrt(a2**2 + b2**2)

    # =========================
    # 3. Master 色相角 h
    # Python atan2 的顺序是 atan2(b, a)
    # 转换到 0~360°
    # =========================
    h2 = math.degrees(math.atan2(b2, a2))

    if h2 < 0:
        h2 += 360

    # =========================
    # 4. ΔL、ΔC、ΔH
    # =========================
    delta_L = L2 - L1
    delta_C = C2 - C1

    delta_a = a2 - a1
    delta_b = b2 - b1

    delta_H_squared = (
        delta_a**2
        + delta_b**2
        - delta_C**2
    )

    # 防止浮点误差导致出现极小负数
    delta_H = math.sqrt(max(0, delta_H_squared))

    # =========================
    # 5. SL
    # =========================
    if L2 < 16:
        SL = 0.511
    else:
        SL = (
            0.040975 * L2
            / (1 + 0.01765 * L2)
        )

    # =========================
    # 6. SC
    # =========================
    SC = (
        0.0638 * C2
        / (1 + 0.0131 * C2)
        + 0.638
    )

    # =========================
    # 7. f
    # =========================
    f = math.sqrt(
        C2**4
        / (C2**4 + 1900)
    )

    # =========================
    # 8. T
    # cos() 要使用弧度
    # =========================
    if 164 <= h2 <= 345:
        T = (
            0.56
            + abs(
                0.2
                * math.cos(
                    math.radians(h2 + 168)
                )
            )
        )
    else:
        T = (
            0.36
            + abs(
                0.4
                * math.cos(
                    math.radians(h2 + 35)
                )
            )
        )

    # =========================
    # 9. SH
    # =========================
    SH = SC * (f * T + 1 - f)

    # =========================
    # 10. 最终 CMC
    # =========================
    cmc = math.sqrt(
        (delta_L / SL)**2
        + (delta_C / SC)**2
        + (delta_H / SH)**2
    )

    return {
        "CMC": cmc,
        "Delta_L": delta_L,
        "Delta_C": delta_C,
        "Delta_H": delta_H,
        "C_current": C1,
        "C_master": C2,
        "h_master": h2,
        "SL": SL,
        "SC": SC,
        "SH": SH,
        "f": f,
        "T": T
    }
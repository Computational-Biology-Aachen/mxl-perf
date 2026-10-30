/* Hand-written Poolman 2000 (mxl-models get_poolman2000). pars ignored.
 * Shared subexpressions factored by hand, constant quotients left for the
 * compiler to fold (no -ffast-math, so only exact constant arithmetic folds). */
#define NADPH 0.21
#define NADP (0.5 - NADPH)
#define CO2 0.2
#define PI_EXT 0.5
#define PROTONS 1.25892541179417e-5
#define KRE 800000000.0

void fcn(int n, double t, const double *y, double *dydt, const double *pars) {
    (void)n; (void)t; (void)pars;
    const double pga = y[0], bpga = y[1], gap = y[2], dhap = y[3], fbp = y[4],
                 f6p = y[5], g6p = y[6], g1p = y[7], sbp = y[8], s7p = y[9],
                 e4p = y[10], x5p = y[11], r5p = y[12], rubp = y[13], ru5p = y[14],
                 atp = y[15];
    const double adp = 0.5 - atp;
    const double pi = 15.0 - atp - 2.0 * bpga - dhap - e4p - f6p - 2.0 * fbp - g1p - g6p
                      - gap - r5p - ru5p - 2.0 * rubp - s7p - 2.0 * sbp - x5p - pga;

    const double translocator =
        (1.0 + 0.74 / PI_EXT) * (dhap / 0.077 + gap / 0.075 + pi / 0.63 + pga / 0.25) + 1.0;
    const double exp_factor = 2.0 / translocator;

    const double rubisco =
        CO2 * rubp * 2.72
        / ((CO2 + 0.0107)
           * (rubp + 0.02 * (fbp / 0.04 + NADPH / 0.07 + pi / 0.9 + sbp / 0.075 + pga / 0.04 + 1.0)));
    const double pgk = KRE * (atp * pga - adp * bpga / 0.00031);
    const double gadph = KRE * (bpga * NADPH * PROTONS - gap * NADP * pi / 16000000.0);
    const double tpi = KRE * (gap - dhap / 22.0);
    const double ald_gap = KRE * (dhap * gap - fbp / 7.1);
    const double ald_e4p = KRE * (dhap * e4p - sbp / 13.0);
    const double fbpase = fbp * 1.6 / (fbp + 0.03 * (f6p / 0.7 + pi / 12.0 + 1.0));
    const double tk_f6p = KRE * (f6p * gap - e4p * x5p / 0.084);
    const double tk_s7p = KRE * (gap * s7p - r5p * x5p / 0.85);
    const double sbpase = sbp * 0.32 / (sbp + 0.013 * (pi / 12.0 + 1.0));
    const double rpi = KRE * (r5p - ru5p / 0.4);
    const double rpe = KRE * (x5p - ru5p / 0.67);
    const double prk =
        atp * ru5p * 7.9992
        / ((ru5p + 0.05 * (pi / 4.0 + rubp / 0.7 + pga / 2.0 + 1.0))
           * (atp * (adp / 2.5 + 1.0) + 0.05 * (adp / 0.4 + 1.0)));
    const double g6pi = KRE * (f6p - g6p / 2.3);
    const double pgm = KRE * (g6p - g1p / 0.058);
    const double ex_pga = pga * exp_factor / 0.25;
    const double ex_gap = gap * exp_factor / 0.075;
    const double ex_dhap = dhap * exp_factor / 0.077;
    const double ex_g1p =
        atp * g1p * 0.32
        / ((g1p + 0.08)
           * (pi * 0.08 / (f6p * 0.02 + fbp * 0.02 + pga * 0.1) + (atp + 0.08) * (adp / 10.0 + 1.0)));
    const double atp_syn = adp * pi * 2.8 / ((adp + 0.014) * (pi + 0.3));

    dydt[0] = 2.0 * rubisco - ex_pga - pgk;
    dydt[1] = pgk - gadph;
    dydt[2] = gadph - ald_gap - ex_gap - tk_f6p - tk_s7p - tpi;
    dydt[3] = tpi - ald_e4p - ald_gap - ex_dhap;
    dydt[4] = ald_gap - fbpase;
    dydt[5] = fbpase - g6pi - tk_f6p;
    dydt[6] = g6pi - pgm;
    dydt[7] = pgm - ex_g1p;
    dydt[8] = ald_e4p - sbpase;
    dydt[9] = sbpase - tk_s7p;
    dydt[10] = tk_f6p - ald_e4p;
    dydt[11] = tk_f6p + tk_s7p - rpe;
    dydt[12] = tk_s7p - rpi;
    dydt[13] = prk - rubisco;
    dydt[14] = rpi + rpe - prk;
    dydt[15] = atp_syn - ex_g1p - pgk - prk;
}

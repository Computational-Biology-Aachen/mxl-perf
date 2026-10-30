/* Hand-written Zhu 2009 (mxl-models get_zhu_2009). pars ignored. */
#define ATP 0.2
void fcn(int n, double t, const double *y, double *dydt, const double *pars) {
    (void)n; (void)t; (void)pars;
    const double rubp = y[0], pga = y[1], dpga = y[2], ru5p = y[3], gap = y[4];
    const double v1 = 3.78 * rubp / (1.0 + rubp);
    const double v2 = 11.75 * ATP * pga / ((ATP + 0.39) * (0.24 + pga));
    const double v3 = 5.04 * dpga / (dpga + 0.5);
    const double v4 = 3.05 * gap / (gap + 0.84);
    const double v5 = 3.0 * ATP * pga / ((ATP + 0.275) * (0.75 + pga));
    const double v6 = 0.1 * gap / (gap + 5.0);
    const double v13 = 8.0 * ATP * ru5p / ((ATP + 0.059) * (0.15 + ru5p));
    dydt[0] = v13 - v1;
    dydt[1] = 2.0 * v1 - v2 - v5;
    dydt[2] = v2 - v3;
    dydt[3] = 0.6 * v4 - v13;
    dydt[4] = v3 - v4 - v6;
}

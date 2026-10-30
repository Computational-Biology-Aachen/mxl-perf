/* Hand-written Lotka-Volterra (mxl-models get_lotka_volterra_v1). pars ignored. */
void fcn(int n, double t, const double *y, double *dydt, const double *pars) {
    (void)n; (void)t; (void)pars;
    const double prey = y[0], predator = y[1];
    dydt[0] = prey * (0.1 - 0.02 * predator);
    dydt[1] = predator * (0.02 * prey - 0.4);
}

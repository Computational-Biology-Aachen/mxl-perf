/* libm for W1b: compiled to its own wasm so model math stays inside wasm. */
#include <math.h>
#define F1(name) double wm_##name(double x) { return name(x); }
F1(exp) F1(log) F1(sin) F1(cos) F1(tan) F1(asin) F1(acos) F1(atan)
F1(sinh) F1(cosh) F1(tanh) F1(asinh) F1(acosh) F1(atanh)
double wm_pow(double a, double b) { return pow(a, b); }
double wm_max(double a, double b) { return fmax(a, b); }
double wm_min(double a, double b) { return fmin(a, b); }
double wm_rem(double a, double b) { return fmod(a, b); }
double wm_factorial(double x) { return tgamma(x + 1.0); }

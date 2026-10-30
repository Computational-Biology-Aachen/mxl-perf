# C semantics for the generated expressions: NaN where Base would throw a DomainError.
import NaNMath
const INFINITY = Inf
const NAN = NaN
log(x) = NaNMath.log(x)
sqrt(x) = NaNMath.sqrt(x)
pow(x, n::Integer) = x^n
pow(x, y) = NaNMath.pow(x, y)
fabs(x) = abs(x)
fmax(a, b) = max(a, b)
fmin(a, b) = min(a, b)
const M_PI = Float64(pi)
const M_E = Float64(MathConstants.e)
const M_LN2 = Base.log(2.0)
const M_LN10 = Base.log(10.0)
const M_SQRT2 = Base.sqrt(2.0)

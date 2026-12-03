// Configuration is immutable for a launch. Only the current forward, variance
// and payoff-specific monitoring state survive between time steps.
struct PathConfig {
    uint n, steps, per_thread, qe, kind, early;
    float forward, strike, barrier, dt, v0, kappa, theta, xi, rho, rho_c;
    float decay, c1, c2, k1, k2, k3, a, k0, immigration;
};
struct PathValue { float value; uint breached, steps_done; };

// Numerical Recipes erfc approximation evaluated for |z|/sqrt(2).
// Work with the survival probability directly to retain positive-tail precision.
inline float survival(float z) {
    float x = abs(z) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.5f*x);
    float h = 0.17087277f;
    h = -0.82215223f + t*h; h = 1.48851587f + t*h;
    h = -1.13520398f + t*h; h = 0.27886807f + t*h;
    h = -0.18628806f + t*h; h = 0.09678418f + t*h;
    h = 0.37409196f + t*h; h = 1.00002368f + t*h;
    float tail = 0.5f*t*exp(-x*x - 1.26551223f + t*h);
    return z >= 0 ? tail : 1.0f-tail;
}

inline float2 shocks(uint path, uint step, Stream s) {
    s.step = step;
    s.dimension = 0;
    float a = path_normal(path,s);
    s.dimension = 1;
    return float2(a,path_normal(path,s));
}

// Near zero, adding one loses the small drift correction in FP32.
inline float log_one_plus(float x) {
    return abs(x)<0.001f ? x*(1.0f+x*(-0.5f+x/3.0f)) : log(1.0f+x);
}

inline void qe_step(thread float &x, thread float &v, float2 z, constant PathConfig &p) {
    float m = v*p.decay + p.immigration;
    float psi = (p.c1*v+p.c2)/(m*m);
    float next, log_m;
    float fallback = -p.k0-(p.k1+0.5f*p.k3)*v;
    if (psi <= 1.5f) {
        float r = 2.0f/psi;
        float b2 = r-1.0f+sqrt(r)*sqrt(r-1.0f);
        float a = m/(1.0f+b2);
        float b = sqrt(b2);
        next = a*(b+z.x)*(b+z.x);
        float q = 2.0f*p.a*a;
        log_m = q<1.0f ? p.a*b2*a/(1.0f-q)-0.5f*log_one_plus(-q) : fallback;
    } else {
        float mass_tail = 2.0f/(psi+1.0f);
        float beta = mass_tail/m;
        float tail = survival(z.x);
        next = tail >= mass_tail ? 0.0f : log(mass_tail/tail)/beta;
        log_m = p.a<beta ? log_one_plus(mass_tail*p.a/(beta-p.a)) : fallback;
    }
    // K1*v cancels analytically against the drift correction.
    x *= exp(-log_m - 0.5f*p.k3*v + p.k2*next + sqrt(p.k3*(v+next))*z.y);
    v = next;
}

inline PathValue simulate_path(uint path, Stream s, constant PathConfig &p) {
    float x=p.forward, v=p.v0, sum=0;
    uint done=0;
    bool barrier=p.kind==3, hit=barrier && x>=p.barrier;
    for (uint j=0; j<p.steps; ++j) {
        if (p.early && hit) break;
        ++done;
        float2 z=shocks(path,j,s);
        if (p.qe) qe_step(x,v,z,p);
        else {
            float vp=max(v,0.0f), sd=sqrt(vp*p.dt);
            x *= exp(-0.5f*vp*p.dt + sd*z.x);
            v += p.kappa*(p.theta-vp)*p.dt + p.xi*sd*(p.rho*z.x+p.rho_c*z.y);
        }
        if (!isfinite(x) || !isfinite(v)) return {NAN,0,done};
        if (p.kind==2) sum+=x;
        if (barrier) hit=hit || x>=p.barrier;
    }
    float basis = p.kind==2 ? sum/float(p.steps) : x;
    if (!isfinite(basis)) return {NAN,0,done};
    float value = p.kind==1 ? p.strike-basis : basis-p.strike;
    return {hit ? 0.0f : max(value,0.0f),uint(hit),done};
}

kernel void heston_groups(constant Stream &s [[buffer(0)]], device Moment *out [[buffer(1)]],
                          constant PathConfig &p [[buffer(2)]], constant float &anchor [[buffer(3)]], GROUP_ARGS) {
    uint lanes=1+(p.n-1)/p.per_thread;
    Moment acc={0,0,0};
    if (i<lanes) {
        for (uint k=0;k<p.per_thread && k<=(p.n-1-i)/lanes;++k) {
            float y=simulate_path(i+k*lanes,s,p).value;
            acc=combine(acc,Moment{1,y-anchor,0});
        }
    }
    group_tree(acc,tmp,lane,width);
    if (!lane) out[group]=tmp[0];
}

// Only the validation prefix materializes shocks. It uses exactly the same
// addressing and normal transform as the timed kernel.
kernel void heston_probe(constant Stream &s [[buffer(0)]], device PathValue *out [[buffer(1)]],
                         constant PathConfig &p [[buffer(2)]], device float2 *pairs [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i>=p.n) return;
    out[i]=simulate_path(i,s,p);
    for (uint j=0;j<p.steps;++j) pairs[i*p.steps+j]=shocks(i,j,s);
}

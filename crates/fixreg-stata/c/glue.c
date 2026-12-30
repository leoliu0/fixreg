/*
    glue.c -- the only code in fixreg that touches the Stata plugin interface (SPI 3.0).

    Compiled by build.rs with -DSYSTEM=OPUNIX|STWIN32 -DSD_FASTMODE and hidden visibility:
    nothing here is exported from the plugin (only the Rust `pginit` / `stata_call` are).
    Observation and variable indices are 1-based, as in Stata.
*/

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "stplugin.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
static inline int rf_ctz64(uint64_t m) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, (unsigned __int64)m);
    return (int)idx;
}
#elif defined(__GNUC__) || defined(__clang__)
static inline int rf_ctz64(uint64_t m) {
    return __builtin_ctzll((unsigned long long)m);
}
#else
static inline int rf_ctz64(uint64_t m) {
    int b = 0;
    while ((m & 1ULL) == 0ULL) { m >>= 1; b++; }
    return b;
}
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RF_HIDDEN __attribute__((visibility("hidden")))
#define RF_LIKELY(x) __builtin_expect(!!(x), 1)
#define RF_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define RF_NOINLINE __attribute__((noinline))
#define RF_ALIGN32 __attribute__((aligned(32)))
#define RF_ALIGN64 __attribute__((aligned(64)))
#else
#define RF_HIDDEN
#define RF_LIKELY(x) (x)
#define RF_UNLIKELY(x) (x)
#define RF_NOINLINE
#define RF_ALIGN32
#define RF_ALIGN64
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define RF_HAVE_X86_AVX2 1
static inline void rf_cpuid_count(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ __volatile__("cpuid"
        : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "a"(leaf), "c"(subleaf));
}
static inline uint32_t rf_xgetbv0(void) {
    uint32_t eax, edx;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0u));
    return eax;
}
static int rf_cpu_simd_level(void) {
    static int cached = -1;
    int v = cached;
    if (RF_LIKELY(v >= 0)) return v;
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    rf_cpuid_count(0u, 0u, &eax, &ebx, &ecx, &edx);
    if (eax < 7u) {
        cached = 0;
        return 0;
    }
    rf_cpuid_count(1u, 0u, &eax, &ebx, &ecx, &edx);
    const uint32_t need1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 23); /* OSXSAVE|AVX|FMA|POPCNT */
    if ((ecx & need1) != need1) {
        cached = 0;
        return 0;
    }
    uint32_t xcr0 = rf_xgetbv0();
    if ((xcr0 & 0x06u) != 0x06u) {
        cached = 0;
        return 0;
    }
    rf_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx);
    if ((ebx & (1u << 5)) == 0u) { /* AVX2 */
        cached = 0;
        return 0;
    }
    int lvl = 1;
    const uint32_t need512 = (1u << 16) | (1u << 17) | (1u << 31); /* AVX512F|AVX512DQ|AVX512VL */
    if ((xcr0 & 0xE6u) == 0xE6u && (ebx & need512) == need512) {
        lvl = 2;
    }
    cached = lvl;
    return lvl;
}
#ifdef RF_TEST_ISA /* tests only: the same limit as `max_isa` in fixreg-core's par.rs */
#include <stdlib.h>
static int rf_max_isa(void) {
    const char *isa = getenv("FIXREG_TEST_ISA");
    return isa && !strcmp(isa, "plain") ? 0 : isa && !strcmp(isa, "avx2") ? 1 : 2;
}
#else
#define rf_max_isa() 2
#endif
static int rf_has_avx2(void) {
    return rf_max_isa() >= 1 && rf_cpu_simd_level() >= 1;
}
static int rf_has_avx512(void) {
    return rf_max_isa() >= 2 && rf_cpu_simd_level() >= 2;
}
#else
#define RF_HAVE_X86_AVX2 0
#endif

RF_HIDDEN ST_plugin *_stata_ = 0;

RF_HIDDEN void rf_set_plugin(void *p) { _stata_ = (ST_plugin *)p; }

RF_HIDDEN int rf_nobs(void) { return SF_nobs(); }
RF_HIDDEN int rf_nvars(void) { return SF_nvars(); }
RF_HIDDEN int rf_in1(void) { return SF_in1(); }
RF_HIDDEN int rf_in2(void) { return SF_in2(); }
RF_HIDDEN int rf_ifobs(int obs) { return SF_ifobs(obs) ? 1 : 0; }

#if defined(SD_SAFEMODE)
#define RF_VDATA_FN (_stata_->safevdata)
#else
#define RF_VDATA_FN (_stata_->vdata)
#endif

/* Row-major read: out[k*nv + j] = value of vars[j] at obs[k] (observation-major access).
   Stata missing values (. and .a-.z) are all >= SV_missval; they are returned as NaN and
   counted in *nmiss. */
RF_HIDDEN int rf_read_rows(const int *vars, int nv, const int *obs, int n, double *out, long long *nmiss) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    long long miss = 0;
    for (int k = 0; k < n; k++) {
        double *row = out + (size_t)k * (size_t)nv;
        int o = obs[k];
        for (int j = 0; j < nv; j++) {
            ST_retcode rc = vdata(vars[j], o, &row[j]);
            if (RF_UNLIKELY(rc != 0)) return rc;
            if (RF_UNLIKELY(row[j] >= mv)) {
                row[j] = NAN;
                miss++;
            }
        }
    }
    *nmiss = miss;
    return 0;
}

/* Number of observations in o1..o2 whose touse value (variable tv) is not 0, or -rc. With
   tv = 0 every observation counts (nothing is read). */
RF_HIDDEN int rf_count_sample(int tv, int o1, int o2) {
    if (tv == 0) return o2 >= o1 ? o2 - o1 + 1 : 0;
    ST_IIIDp vdata = RF_VDATA_FN;
    int c = 0;
    for (int o = o1; o <= o2; o++) {
        ST_double t;
        ST_retcode rc = vdata(tv, o, &t);
        if (rc) return -rc;
        c += (t != 0);
    }
    return c;
}

/* Sample scan for cmd=prepare over o1..o2: for the c-th observation whose touse value
   (variable tv; tv = 0: every observation, touse is not read) is not 0, writes the observation
   to obs_out[c] (when obs_out != NULL), column variables to cols[j][c], and block variables
   to block[c * nblock + j] (NaN for missing, counted in *nmiss); every output has room for cap
   observations. Returns the number of observations written, -rc on a Stata error, or -9999
   when more than cap are found. */
RF_HIDDEN int rf_read_sample(int tv, const int *col_vars, int ncols, double *const *cols, const int *block_vars,
                             int nblock, double *block, int o1, int o2, int cap, int *obs_out, long long *nmiss) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    long long miss = 0;
    int c = 0;
    int cv[32];
    double *cp[32];
    int bv[32];
    int stacked = (ncols >= 0 && ncols <= 32 && nblock >= 0 && nblock <= 32);
    if (stacked) {
        for (int j = 0; j < ncols; j++) {
            cv[j] = col_vars[j];
            cp[j] = cols[j];
        }
        for (int j = 0; j < nblock; j++) bv[j] = block_vars[j];
    }

#define RF_READ_ONE(var, dst) do { \
    ST_retcode _rc = vdata((var), o, &(dst)); \
    if (RF_UNLIKELY(_rc != 0)) return -(int)_rc; \
    if (RF_UNLIKELY((dst) >= mv)) { \
        (dst) = NAN; \
        miss++; \
    } \
} while (0)

    if (tv == 0) {
        long long n = (o2 >= o1) ? ((long long)o2 - (long long)o1 + 1) : 0;
        if (n > cap) return -9999;
        if (!obs_out && stacked && ncols == 2 && nblock == 2) {
            int cv0 = cv[0], cv1 = cv[1], bv0 = bv[0], bv1 = bv[1];
            double *p0 = cp[0], *p1 = cp[1], *row = block;
            for (int o = o1; o <= o2; o++, c++, row += 2) {
                RF_READ_ONE(cv0, p0[c]);
                RF_READ_ONE(cv1, p1[c]);
                RF_READ_ONE(bv0, row[0]);
                RF_READ_ONE(bv1, row[1]);
            }
        } else if (!obs_out && stacked && ncols == 3 && nblock == 2) {
            int cv0 = cv[0], cv1 = cv[1], cv2 = cv[2], bv0 = bv[0], bv1 = bv[1];
            double *p0 = cp[0], *p1 = cp[1], *p2 = cp[2], *row = block;
            for (int o = o1; o <= o2; o++, c++, row += 2) {
                RF_READ_ONE(cv0, p0[c]);
                RF_READ_ONE(cv1, p1[c]);
                RF_READ_ONE(cv2, p2[c]);
                RF_READ_ONE(bv0, row[0]);
                RF_READ_ONE(bv1, row[1]);
            }
        } else if (!obs_out && stacked && ncols == 4 && nblock == 2) {
            int cv0 = cv[0], cv1 = cv[1], cv2 = cv[2], cv3 = cv[3], bv0 = bv[0], bv1 = bv[1];
            double *p0 = cp[0], *p1 = cp[1], *p2 = cp[2], *p3 = cp[3], *row = block;
            for (int o = o1; o <= o2; o++, c++, row += 2) {
                RF_READ_ONE(cv0, p0[c]);
                RF_READ_ONE(cv1, p1[c]);
                RF_READ_ONE(cv2, p2[c]);
                RF_READ_ONE(cv3, p3[c]);
                RF_READ_ONE(bv0, row[0]);
                RF_READ_ONE(bv1, row[1]);
            }
        } else if (!obs_out && stacked && ncols == 3 && nblock == 6) {
            int cv0 = cv[0], cv1 = cv[1], cv2 = cv[2];
            int bv0 = bv[0], bv1 = bv[1], bv2 = bv[2], bv3 = bv[3], bv4 = bv[4], bv5 = bv[5];
            double *p0 = cp[0], *p1 = cp[1], *p2 = cp[2], *row = block;
            for (int o = o1; o <= o2; o++, c++, row += 6) {
                RF_READ_ONE(cv0, p0[c]);
                RF_READ_ONE(cv1, p1[c]);
                RF_READ_ONE(cv2, p2[c]);
                RF_READ_ONE(bv0, row[0]);
                RF_READ_ONE(bv1, row[1]);
                RF_READ_ONE(bv2, row[2]);
                RF_READ_ONE(bv3, row[3]);
                RF_READ_ONE(bv4, row[4]);
                RF_READ_ONE(bv5, row[5]);
            }
        } else if (!obs_out && stacked && ncols == 3 && nblock == 11) {
            int cv0 = cv[0], cv1 = cv[1], cv2 = cv[2];
            int bv0 = bv[0], bv1 = bv[1], bv2 = bv[2], bv3 = bv[3], bv4 = bv[4], bv5 = bv[5];
            int bv6 = bv[6], bv7 = bv[7], bv8 = bv[8], bv9 = bv[9], bv10 = bv[10];
            double *p0 = cp[0], *p1 = cp[1], *p2 = cp[2], *row = block;
            for (int o = o1; o <= o2; o++, c++, row += 11) {
                RF_READ_ONE(cv0, p0[c]);
                RF_READ_ONE(cv1, p1[c]);
                RF_READ_ONE(cv2, p2[c]);
                RF_READ_ONE(bv0, row[0]);
                RF_READ_ONE(bv1, row[1]);
                RF_READ_ONE(bv2, row[2]);
                RF_READ_ONE(bv3, row[3]);
                RF_READ_ONE(bv4, row[4]);
                RF_READ_ONE(bv5, row[5]);
                RF_READ_ONE(bv6, row[6]);
                RF_READ_ONE(bv7, row[7]);
                RF_READ_ONE(bv8, row[8]);
                RF_READ_ONE(bv9, row[9]);
                RF_READ_ONE(bv10, row[10]);
            }
        } else if (!obs_out && stacked && ncols == 3 && nblock >= 4) {
            int cv0 = cv[0], cv1 = cv[1], cv2 = cv[2];
            double *p0 = cp[0], *p1 = cp[1], *p2 = cp[2], *row = block;
            for (int o = o1; o <= o2; o++, c++, row += nblock) {
                RF_READ_ONE(cv0, p0[c]);
                RF_READ_ONE(cv1, p1[c]);
                RF_READ_ONE(cv2, p2[c]);
                for (int j = 0; j < nblock; j++) {
                    RF_READ_ONE(bv[j], row[j]);
                }
            }
        } else if (stacked) {
            double *row = nblock > 0 ? block : NULL;
            for (int o = o1; o <= o2; o++) {
                if (obs_out) obs_out[c] = o;
                for (int j = 0; j < ncols; j++) {
                    RF_READ_ONE(cv[j], cp[j][c]);
                }
                if (nblock > 0) {
                    for (int j = 0; j < nblock; j++) {
                        RF_READ_ONE(bv[j], row[j]);
                    }
                    row += nblock;
                }
                c++;
            }
        } else {
            double *row = nblock > 0 ? block : NULL;
            for (int o = o1; o <= o2; o++) {
                if (obs_out) obs_out[c] = o;
                for (int j = 0; j < ncols; j++) {
                    RF_READ_ONE(col_vars[j], cols[j][c]);
                }
                if (nblock > 0) {
                    for (int j = 0; j < nblock; j++) {
                        RF_READ_ONE(block_vars[j], row[j]);
                    }
                    row += nblock;
                }
                c++;
            }
        }
    } else if (stacked) {
        double *row = nblock > 0 ? block : NULL;
        for (int o = o1; o <= o2; o++) {
            ST_double t;
            ST_retcode rc = vdata(tv, o, &t);
            if (rc) return -(int)rc;
            if (t == 0) continue;
            if (c == cap) return -9999;
            if (obs_out) obs_out[c] = o;
            for (int j = 0; j < ncols; j++) {
                RF_READ_ONE(cv[j], cp[j][c]);
            }
            if (nblock > 0) {
                for (int j = 0; j < nblock; j++) {
                    RF_READ_ONE(bv[j], row[j]);
                }
                row += nblock;
            }
            c++;
        }
    } else {
        double *row = nblock > 0 ? block : NULL;
        for (int o = o1; o <= o2; o++) {
            ST_double t;
            ST_retcode rc = vdata(tv, o, &t);
            if (rc) return -(int)rc;
            if (t == 0) continue;
            if (c == cap) return -9999;
            if (obs_out) obs_out[c] = o;
            for (int j = 0; j < ncols; j++) {
                RF_READ_ONE(col_vars[j], cols[j][c]);
            }
            if (nblock > 0) {
                for (int j = 0; j < nblock; j++) {
                    RF_READ_ONE(block_vars[j], row[j]);
                }
                row += nblock;
            }
            c++;
        }
    }
#undef RF_READ_ONE
    *nmiss = miss;
    return c;
}

static uint32_t rf_next_pow2_cap(uint32_t need) {
    if (need <= 64u) return 64u;
    if (need >= 65536u) return 65536u;
    uint32_t p = 64u;
    while (p < need) p <<= 1;
    return p;
}

/* Fused factor mode probe over up to 32 sampled active observations in o1..=o2:
   0 = f64 fallback, 1 = sorted non-decreasing integers -> u32 (with bases_out[f]),
   2 = small-range integers -> direct table in [0..caps_out[f]) (with bases_out[f], caps_out[f] <= 65536).
   Returns 1 if at least one factor takes mode 1 or 2, 0 if all take mode 0, or -rc on error. */
RF_HIDDEN int rf_probe_sample_factors(
    int tv,
    const int *fac_vars,
    int nfac,
    int o1,
    int o2,
    int *modes_out,
    double *bases_out,
    uint32_t *caps_out
) {
    if (nfac <= 0 || nfac > 16 || o2 < o1) return 0;
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int obs[32];
    int m = 0;
    long long span = (long long)o2 - (long long)o1 + 1;
    if (span < 16) return 0;
    if (tv == 0) {
        m = 32;
        for (int k = 0; k < 32; k++) {
            obs[k] = o1 + (int)(((long long)k * (span - 1)) / 31);
        }
    } else {
        for (int k = 0; k < 64 && m < 32; k++) {
            int o = o1 + (int)(((long long)k * (span - 1)) / 63);
            ST_double t;
            ST_retcode rc = vdata(tv, o, &t);
            if (rc) return -(int)rc;
            if (t != 0) obs[m++] = o;
        }
        if (m < 16) return 0;
    }
    int any_fast = 0;
    for (int f = 0; f < nfac; f++) {
        int var = fac_vars[f];
        int all_int = 1;
        int sorted = 1;
        double prev = 0.0, smin = 0.0, smax = 0.0, vfirst = 0.0, vlast = 0.0;
        for (int k = 0; k < m; k++) {
            ST_double v;
            ST_retcode rc = vdata(var, obs[k], &v);
            if (rc) return -(int)rc;
            if (v >= mv || isnan(v) || v != trunc(v) || fabs(v) >= 4.5e15) {
                all_int = 0;
                break;
            }
            if (k == 0) {
                vfirst = prev = smin = smax = v;
            } else {
                if (v < prev) sorted = 0;
                if (v < smin) smin = v;
                if (v > smax) smax = v;
                prev = v;
            }
            vlast = v;
        }
        if (!all_int) {
            modes_out[f] = 0;
            bases_out[f] = 0.0;
            caps_out[f] = 0u;
            continue;
        }
        if (sorted && (vlast - vfirst) < 4294967294.0) {
            modes_out[f] = 1;
            bases_out[f] = vfirst;
            caps_out[f] = 0u;
            any_fast = 1;
        } else if ((smax - smin) < 65536.0) {
            double base;
            uint32_t cap;
            if (smin >= 1.0 && smax <= 65536.0) {
                base = 1.0;
                cap = rf_next_pow2_cap((uint32_t)smax * 2u);
            } else if (smin >= 0.0 && smax < 65536.0) {
                base = 0.0;
                cap = rf_next_pow2_cap(((uint32_t)smax + 1u) * 2u);
            } else {
                double headroom = floor((65535.0 - (smax - smin)) * 0.25);
                if (headroom < 0.0) headroom = 0.0;
                base = smin - headroom;
                cap = 65536u;
            }
            if (fabs(base) < 4.5e15 && fabs(base + (double)cap) < 4.5e15) {
                modes_out[f] = 2;
                bases_out[f] = base;
                caps_out[f] = cap;
                any_fast = 1;
            } else {
                modes_out[f] = 0;
                bases_out[f] = 0.0;
                caps_out[f] = 0u;
            }
        } else {
            modes_out[f] = 0;
            bases_out[f] = 0.0;
            caps_out[f] = 0u;
        }
    }
    return any_fast;
}

typedef struct {
    int hc, fdn, idr, ndn;
    uint64_t fc, fn, fp, cc, cn, cp;
} rf_m1_state;

typedef struct {
    int var;
    double fb;
    double capd;
    uint32_t cap;
    uint32_t *fu;
    uint32_t *dcnt;
    uint32_t *dpos;
    uint32_t dmin;
    uint32_t dmax;
} rf_m2_state;

static inline void rf_m1_update_code(
    uint32_t code,
    int sep,
    int drop_singletons,
    uint8_t ynz,
    rf_m1_state *st,
    uint64_t *fault_p
) {
    uint64_t ucode = (uint64_t)code;
    if (RF_LIKELY(st->hc && ucode == st->cc)) {
        st->cn++;
        if (sep) st->cp += (uint64_t)ynz;
    } else if (!st->hc) {
        st->hc = 1;
        st->fc = ucode;
        st->cc = ucode;
        st->cn = 1;
        if (sep) st->cp = (uint64_t)ynz;
    } else if (RF_UNLIKELY(ucode < st->cc)) {
        *fault_p |= 1ULL;
    } else {
        if (RF_UNLIKELY(ucode > st->cc + 1ULL)) st->ndn = 1;
        if (!st->fdn) {
            st->fn = st->cn;
            if (sep) st->fp = st->cp;
            st->fdn = 1;
        } else {
            uint64_t rn = st->cn;
            if (sep) {
                uint64_t rp = st->cp;
                if ((drop_singletons && rn == 1ULL) || rp == 0ULL) st->idr = 1;
            } else {
                if (drop_singletons && rn == 1ULL) st->idr = 1;
            }
        }
        st->cc = ucode;
        st->cn = 1;
        if (sep) st->cp = (uint64_t)ynz;
    }
}

static inline void rf_m1_scalar_val(
    double v,
    double fb0,
    int sep,
    int drop_singletons,
    uint8_t ynz,
    uint32_t *fu_dst,
    rf_m1_state *st,
    uint64_t *fault_p
) {
    double d = v - fb0;
    if (RF_UNLIKELY(!(d >= 0.0 && d < 4294967294.0))) {
        *fault_p |= 1ULL;
        return;
    }
    uint32_t code = (uint32_t)d;
    if (RF_UNLIKELY((double)code != d)) {
        *fault_p |= 1ULL;
        return;
    }
    *fu_dst = code;
    rf_m1_update_code(code, sep, drop_singletons, ynz, st, fault_p);
}

static inline void rf_m2_scalar_val(
    double v,
    int sep,
    uint8_t ynz,
    uint64_t fbit,
    uint32_t *fu_dst,
    rf_m2_state *m2,
    uint64_t *fault_p
) {
    double d = v - m2->fb;
    if (RF_UNLIKELY(!(d >= 0.0 && d < m2->capd))) {
        *fault_p |= fbit;
        return;
    }
    uint32_t idx = (uint32_t)d;
    if (RF_UNLIKELY((double)idx != d)) {
        *fault_p |= fbit;
        return;
    }
    *fu_dst = idx;
    m2->dcnt[idx]++;
    if (sep && ynz) m2->dpos[idx]++;
    if (idx < m2->dmin) m2->dmin = idx;
    if (idx > m2->dmax) m2->dmax = idx;
}

static RF_NOINLINE int rf_find_vdata_error(
    ST_IIIDp vdata,
    int o_base,
    int nb,
    int fv0,
    int nf,
    const rf_m2_state *m2s,
    const int *bv,
    int nb_cols,
    int sep
) {
    ST_double tmp;
    for (int k = 0; k < nb; k++) {
        int o = o_base + k;
        if (sep) {
            for (int j = 0; j < nb_cols; j++) {
                ST_retcode rc = vdata(bv[j], o, &tmp);
                if (rc != 0) return -(int)rc;
            }
            ST_retcode rc = vdata(fv0, o, &tmp);
            if (rc != 0) return -(int)rc;
            for (int j = 0; j < nf - 1; j++) {
                rc = vdata(m2s[j].var, o, &tmp);
                if (rc != 0) return -(int)rc;
            }
        } else {
            ST_retcode rc = vdata(fv0, o, &tmp);
            if (rc != 0) return -(int)rc;
            for (int j = 0; j < nf - 1; j++) {
                rc = vdata(m2s[j].var, o, &tmp);
                if (rc != 0) return -(int)rc;
            }
            for (int j = 0; j < nb_cols; j++) {
                rc = vdata(bv[j], o, &tmp);
                if (rc != 0) return -(int)rc;
            }
        }
    }
    return -198;
}

static RF_NOINLINE void rf_process_miss_batch(
    int nf,
    int nb_cols,
    int sep,
    ST_double mv,
    int drop_singletons,
    const double bf[4][64],
    double *row_base,
    double fb0,
    uint32_t *fu0,
    rf_m1_state *st0,
    rf_m2_state *m2s,
    int nb,
    int c,
    uint8_t *y_flags_out,
    long long *miss_p,
    uint64_t *fault_p,
    int *any_neg_p
) {
    for (int k = 0; k < nb; k++) {
        double *row = row_base + (size_t)k * (size_t)nb_cols;
        if (sep) {
            for (int j = 0; j < nb_cols; j++) {
                if (RF_UNLIKELY(row[j] >= mv)) {
                    row[j] = NAN;
                    (*miss_p)++;
                }
            }
            double yv = row[0];
            if (RF_UNLIKELY(yv < 0.0)) *any_neg_p = 1;
            uint8_t ynz = (uint8_t)(yv != 0.0);
            y_flags_out[c + k] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2);
            double v0 = bf[0][k];
            if (RF_UNLIKELY(v0 >= mv)) {
                (*miss_p)++;
                *fault_p |= 1ULL;
            } else {
                rf_m1_scalar_val(v0, fb0, 1, drop_singletons, ynz, &fu0[c + k], st0, fault_p);
            }
            for (int j = 0; j < nf - 1; j++) {
                double vj = bf[1 + j][k];
                uint64_t fbit = 2ULL << j;
                if (RF_UNLIKELY(vj >= mv)) {
                    (*miss_p)++;
                    *fault_p |= fbit;
                } else {
                    rf_m2_scalar_val(vj, 1, ynz, fbit, &m2s[j].fu[c + k], &m2s[j], fault_p);
                }
            }
        } else {
            double v0 = bf[0][k];
            if (RF_UNLIKELY(v0 >= mv)) {
                (*miss_p)++;
                *fault_p |= 1ULL;
            } else {
                rf_m1_scalar_val(v0, fb0, 0, drop_singletons, 0, &fu0[c + k], st0, fault_p);
            }
            for (int j = 0; j < nf - 1; j++) {
                double vj = bf[1 + j][k];
                uint64_t fbit = 2ULL << j;
                if (RF_UNLIKELY(vj >= mv)) {
                    (*miss_p)++;
                    *fault_p |= fbit;
                } else {
                    rf_m2_scalar_val(vj, 0, 0, fbit, &m2s[j].fu[c + k], &m2s[j], fault_p);
                }
            }
            for (int j = 0; j < nb_cols; j++) {
                if (RF_UNLIKELY(row[j] >= mv)) {
                    row[j] = NAN;
                    (*miss_p)++;
                }
            }
        }
    }
}

#define RF_LEAF_GATHER_FE(vdata, o, k, NF, fv0, fv1, fv2, fv3, bf, rc) do { \
    (rc) |= (vdata)((fv0), (o), &(bf)[0][(k)]); \
    if ((NF) >= 2) (rc) |= (vdata)((fv1), (o), &(bf)[1][(k)]); \
    if ((NF) >= 3) (rc) |= (vdata)((fv2), (o), &(bf)[2][(k)]); \
    if ((NF) >= 4) (rc) |= (vdata)((fv3), (o), &(bf)[3][(k)]); \
} while (0)

#define RF_LEAF_GATHER(vdata, o_base, nb_rows, NF, NB, fv0, m2s, bv, bf, row_base, err_rc) do { \
    ST_retcode _rc = 0; \
    double *_rp = (row_base); \
    for (int _k = 0; _k < (nb_rows); _k++, _rp += (NB)) { \
        int _o = (o_base) + _k; \
        _rc |= (vdata)((fv0), _o, &(bf)[0][_k]); \
        if ((NF) >= 2) _rc |= (vdata)((m2s)[0].var, _o, &(bf)[1][_k]); \
        if ((NF) >= 3) _rc |= (vdata)((m2s)[1].var, _o, &(bf)[2][_k]); \
        if ((NF) >= 4) _rc |= (vdata)((m2s)[2].var, _o, &(bf)[3][_k]); \
        for (int _b = 0; _b < (NB); _b++) { \
            _rc |= (vdata)((bv)[_b], _o, &_rp[_b]); \
        } \
    } \
    (err_rc) = _rc; \
} while (0)

#define RF_LEAF_GATHER_CACHED(vdata, o_base, nb_rows, NF, NB, fv0, fv1, fv2, fv3, bv, bf, row_base, err_rc) do { \
    ST_retcode _rc = 0; \
    double *_rp = (row_base); \
    if ((NB) == 2) { \
        const int _b0 = (bv)[0], _b1 = (bv)[1]; \
        for (int _k = 0; _k < (nb_rows); _k++, _rp += 2) { \
            int _o = (o_base) + _k; \
            RF_LEAF_GATHER_FE(vdata, _o, _k, NF, fv0, fv1, fv2, fv3, bf, _rc); \
            _rc |= (vdata)(_b0, _o, &_rp[0]); \
            _rc |= (vdata)(_b1, _o, &_rp[1]); \
        } \
    } else { \
        for (int _k = 0; _k < (nb_rows); _k++, _rp += (NB)) { \
            int _o = (o_base) + _k; \
            RF_LEAF_GATHER_FE(vdata, _o, _k, NF, fv0, fv1, fv2, fv3, bf, _rc); \
            for (int _b = 0; _b < (NB); _b++) { \
                _rc |= (vdata)((bv)[_b], _o, &_rp[_b]); \
            } \
        } \
    } \
    (err_rc) = _rc; \
} while (0)

#if RF_HAVE_X86_AVX2
static inline __attribute__((always_inline, target("avx2"))) void rf_stream_copy_f64(double *dst, const double *src, int n) {
    int i = 0;
    while (i < n && (((uintptr_t)(dst + i)) & 63U) != 0U) {
        dst[i] = src[i];
        i++;
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_stream_pd(dst + i, _mm256_loadu_pd(src + i));
        _mm256_stream_pd(dst + i + 4, _mm256_loadu_pd(src + i + 4));
    }
    for (; i < n; i++) {
        dst[i] = src[i];
    }
}

static inline __attribute__((always_inline, target("avx512f"))) void rf_stream_copy_f64_avx512(double *dst, const double *src, int n) {
    int i = 0;
    while (i < n && (((uintptr_t)(dst + i)) & 63U) != 0U) {
        dst[i] = src[i];
        i++;
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_stream_pd(dst + i, _mm512_loadu_pd(src + i));
    }
    for (; i < n; i++) {
        dst[i] = src[i];
    }
}

static inline __attribute__((always_inline)) uint64_t rf_mask8_to_bytes(uint8_t m) {
    uint64_t t = (((uint64_t)m * 0x0101010101010101ULL) & 0x8040201008040201ULL) + 0x00406070787C7E7FULL;
    return (t >> 7) & 0x0101010101010101ULL;
}

static inline __attribute__((always_inline)) uint32_t rf_mask4_to_bytes(uint32_t m) {
    uint32_t t = ((m * 0x01010101U) & 0x08040201U) + 0x787C7E7FU;
    return (t >> 7) & 0x01010101U;
}

#define RF_DEFINE_FUSED_LEAF_AVX512(NAME, NF, NB, SEP) \
static RF_NOINLINE __attribute__((target("avx512f,avx512dq,avx512vl,avx2,popcnt"))) int NAME##_avx512( \
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons, \
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0, \
    rf_m2_state *m2s, const int *bv_in, double *block, uint8_t *y_flags_out, \
    long long *miss_out, uint64_t *fault_out, int *any_neg_out, double *sums4_out \
) { \
    int bv[16]; \
    for (int j = 0; j < (NB); j++) bv[j] = bv_in[j]; \
    RF_ALIGN64 double bf[4][64]; \
    RF_ALIGN64 double bmod[64 * 16]; \
    const int use_nt = (((NB) >= 4) && (((long long)o2 - (long long)o1 + 1LL) * (long long)(NB) >= 400000LL)) \
        || (((NB) == 2) && (((long long)o2 - (long long)o1 + 1LL) * (long long)(NB) >= 1000000LL)); \
    const __m512d vmv = _mm512_set1_pd(mv); \
    const __m512d vzero = _mm512_setzero_pd(); \
    const __m512d vfb0 = _mm512_set1_pd(fb0); \
    const __m512d vmax_i32 = _mm512_set1_pd(2147483647.0); \
    const __m512i vidx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14); \
    const __m512i vidx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15); \
    (void)vidx_even; \
    (void)vidx_odd; \
    int sums_ok = (SEP) && ((NB) == 2) && (sums4_out != NULL); \
    size_t sums_blk = 0; (void)sums_blk; \
    __m512d vsy = vzero, vsy2 = vzero, vsx = vzero, vsx2 = vzero; \
    double s_sy = 0.0, s_sy2 = 0.0, s_sx = 0.0, s_sx2 = 0.0; \
    (void)vsy; (void)vsy2; (void)vsx; (void)vsx2; \
    (void)s_sy; (void)s_sy2; (void)s_sx; (void)s_sx2; \
    __m256i vmin1 = _mm256_set1_epi32((int)m2s[0].dmin), vmax1 = _mm256_set1_epi32((int)m2s[0].dmax); \
    __m256i vmin2 = ((NF) >= 3) ? _mm256_set1_epi32((int)m2s[1].dmin) : _mm256_setzero_si256(); \
    __m256i vmax2 = ((NF) >= 3) ? _mm256_set1_epi32((int)m2s[1].dmax) : _mm256_setzero_si256(); \
    __m256i vmin3 = ((NF) >= 4) ? _mm256_set1_epi32((int)m2s[2].dmin) : _mm256_setzero_si256(); \
    __m256i vmax3 = ((NF) >= 4) ? _mm256_set1_epi32((int)m2s[2].dmax) : _mm256_setzero_si256(); \
    const int fv1 = ((NF) >= 2) ? m2s[0].var : 0; \
    const int fv2 = ((NF) >= 3) ? m2s[1].var : 0; \
    const int fv3 = ((NF) >= 4) ? m2s[2].var : 0; \
    rf_m1_state st = *st0; \
    long long miss = *miss_out; \
    uint64_t fault = *fault_out; \
    int any_neg = *any_neg_out; \
    int c = 0; \
    for (int o_base = o1; o_base <= o2; ) { \
        int rem = o2 - o_base + 1; \
        int nb = (rem > 64) ? 64 : rem; \
        double *row_base = block + (size_t)c * (size_t)(NB); \
        double *work_base = use_nt ? bmod : row_base; \
        ST_retcode err_rc; \
        RF_LEAF_GATHER_CACHED(vdata, o_base, nb, NF, NB, fv0, fv1, fv2, fv3, bv, bf, work_base, err_rc); \
        if (RF_UNLIKELY(err_rc != 0)) { \
            if (use_nt) _mm_sfence(); \
            *miss_out = miss; *fault_out = fault; *any_neg_out = any_neg; *st0 = st; \
            return rf_find_vdata_error(vdata, o_base, nb, fv0, NF, m2s, bv, NB, SEP); \
        } \
        int any_miss = 0; \
        { \
            __mmask8 mmask = 0; \
            int k = 0; \
            for (; k + 8 <= nb; k += 8) { \
                for (int f = 0; f < (NF); f++) { \
                    __m512d v = _mm512_load_pd(&bf[f][k]); \
                    mmask |= _mm512_cmp_pd_mask(v, vmv, _CMP_GE_OQ); \
                } \
            } \
            for (; k < nb; k++) { \
                for (int f = 0; f < (NF); f++) any_miss |= (bf[f][k] >= mv); \
            } \
            int tot_dbl = nb * (NB); \
            int i = 0; \
            for (; i + 8 <= tot_dbl; i += 8) { \
                __m512d v = _mm512_loadu_pd(work_base + i); \
                mmask |= _mm512_cmp_pd_mask(v, vmv, _CMP_GE_OQ); \
            } \
            for (; i < tot_dbl; i++) any_miss |= (work_base[i] >= mv); \
            any_miss |= (mmask != 0); \
        } \
        if (RF_UNLIKELY(any_miss)) { \
            sums_ok = 0; \
            rf_process_miss_batch(NF, NB, SEP, mv, drop_singletons, bf, work_base, fb0, fu0, &st, m2s, nb, c, y_flags_out, &miss, &fault, &any_neg); \
            if (use_nt) rf_stream_copy_f64_avx512(row_base, bmod, nb * (NB)); \
            if ((NF) >= 2) { \
                vmin1 = _mm256_min_epu32(vmin1, _mm256_set1_epi32((int)m2s[0].dmin)); \
                vmax1 = _mm256_max_epu32(vmax1, _mm256_set1_epi32((int)m2s[0].dmax)); \
            } \
            if ((NF) >= 3) { \
                vmin2 = _mm256_min_epu32(vmin2, _mm256_set1_epi32((int)m2s[1].dmin)); \
                vmax2 = _mm256_max_epu32(vmax2, _mm256_set1_epi32((int)m2s[1].dmax)); \
            } \
            if ((NF) >= 4) { \
                vmin3 = _mm256_min_epu32(vmin3, _mm256_set1_epi32((int)m2s[2].dmin)); \
                vmax3 = _mm256_max_epu32(vmax3, _mm256_set1_epi32((int)m2s[2].dmax)); \
            } \
            c += nb; \
            o_base += nb; \
            continue; \
        } \
        uint8_t ynz[64]; \
        uint64_t ynz_bits = 0ULL; \
        (void)ynz_bits; \
        if (SEP) { \
            if ((NB) == 2) { \
                int k = 0; \
                for (; k + 8 <= nb; k += 8) { \
                    __m512d v0 = _mm512_loadu_pd(work_base + (size_t)k * 2U); \
                    __m512d v1 = _mm512_loadu_pd(work_base + (size_t)k * 2U + 8U); \
                    __m512d vy = _mm512_permutex2var_pd(v0, vidx_even, v1); \
                    if (sums_ok) { \
                        __m512d vx = _mm512_permutex2var_pd(v0, vidx_odd, v1); \
                        vsy = _mm512_add_pd(vsy, vy); \
                        vsy2 = _mm512_add_pd(vsy2, _mm512_mul_pd(vy, vy)); \
                        vsx = _mm512_add_pd(vsx, vx); \
                        vsx2 = _mm512_add_pd(vsx2, _mm512_mul_pd(vx, vx)); \
                    } \
                    __mmask8 nz_m = _mm512_cmp_pd_mask(vy, vzero, _CMP_NEQ_OQ); \
                    __mmask8 neg_m = _mm512_cmp_pd_mask(vy, vzero, _CMP_LT_OQ); \
                    uint64_t nz_b = rf_mask8_to_bytes((uint8_t)nz_m); \
                    uint64_t fl_b = nz_b; \
                    if (RF_UNLIKELY(neg_m != 0)) { \
                        any_neg = 1; \
                        fl_b = nz_b + rf_mask8_to_bytes((uint8_t)neg_m); \
                    } \
                    memcpy(ynz + k, &nz_b, 8); \
                    memcpy(y_flags_out + c + k, &fl_b, 8); \
                    ynz_bits |= ((uint64_t)(uint8_t)nz_m) << k; \
                } \
                for (; k < nb; k++) { \
                    double yv = work_base[(size_t)k * 2U]; \
                    if (sums_ok) { \
                        double xv = work_base[(size_t)k * 2U + 1U]; \
                        s_sy += yv; s_sy2 += yv * yv; s_sx += xv; s_sx2 += xv * xv; \
                    } \
                    if (RF_UNLIKELY(yv < 0.0)) any_neg = 1; \
                    uint8_t nz = (uint8_t)(yv != 0.0); \
                    ynz[k] = nz; \
                    ynz_bits |= ((uint64_t)nz) << k; \
                    y_flags_out[c + k] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2); \
                } \
            } else { \
                for (int k = 0; k < nb; k++) { \
                    double yv = work_base[(size_t)k * (size_t)(NB)]; \
                    if (RF_UNLIKELY(yv < 0.0)) any_neg = 1; \
                    uint8_t nz = (uint8_t)(yv != 0.0); \
                    ynz[k] = nz; \
                    ynz_bits |= ((uint64_t)nz) << k; \
                    y_flags_out[c + k] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2); \
                } \
            } \
        } \
        if (use_nt) rf_stream_copy_f64_avx512(row_base, bmod, nb * (NB)); \
        { \
            int k = 0; \
            for (; k + 8 <= nb; k += 8) { \
                __m512d v = _mm512_load_pd(&bf[0][k]); \
                __m512d d = _mm512_sub_pd(v, vfb0); \
                __mmask8 ok = _mm512_cmp_pd_mask(d, vzero, _CMP_GE_OQ) & _mm512_cmp_pd_mask(d, vmax_i32, _CMP_LT_OQ); \
                __m256i ci = _mm512_cvttpd_epi32(d); \
                ok &= _mm512_cmp_pd_mask(d, _mm512_cvtepi32_pd(ci), _CMP_EQ_OQ); \
                if (RF_LIKELY(ok == 0xFF)) { \
                    _mm256_storeu_si256((__m256i *)(fu0 + c + k), ci); \
                    if (RF_LIKELY(st.hc && st.cc <= 2147483647ULL && _mm256_cmpeq_epi32_mask(ci, _mm256_set1_epi32((int)st.cc)) == 0xFF)) { \
                        st.cn += 8ULL; \
                        if (SEP) { \
                            st.cp += (uint64_t)__builtin_popcount((unsigned)((ynz_bits >> k) & 0xFFU)); \
                        } \
                    } else { \
                        uint32_t tmp_c[8]; \
                        _mm256_storeu_si256((__m256i *)tmp_c, ci); \
                        for (int t = 0; t < 8; t++) { \
                            rf_m1_update_code(tmp_c[t], SEP, drop_singletons, (SEP) ? ynz[k + t] : 0, &st, &fault); \
                        } \
                    } \
                } else { \
                    for (int t = 0; t < 8; t++) { \
                        rf_m1_scalar_val(bf[0][k + t], fb0, SEP, drop_singletons, (SEP) ? ynz[k + t] : 0, &fu0[c + k + t], &st, &fault); \
                    } \
                } \
            } \
            for (; k < nb; k++) { \
                rf_m1_scalar_val(bf[0][k], fb0, SEP, drop_singletons, (SEP) ? ynz[k] : 0, &fu0[c + k], &st, &fault); \
            } \
        } \
        for (int j = 0; j < (NF) - 1; j++) { \
            rf_m2_state *const m2 = &m2s[j]; \
            const __m512d vfb = _mm512_set1_pd(m2->fb); \
            const __m512d vcap = _mm512_set1_pd(m2->capd); \
            uint32_t *const fu = m2->fu; \
            uint32_t *const dcnt = m2->dcnt; \
            uint32_t *const dpos = m2->dpos; \
            const uint64_t fbit = 2ULL << j; \
            __m256i vmin = (j == 0) ? vmin1 : ((j == 1) ? vmin2 : vmin3); \
            __m256i vmax = (j == 0) ? vmax1 : ((j == 1) ? vmax2 : vmax3); \
            int k = 0; \
            for (; k + 8 <= nb; k += 8) { \
                __m512d v = _mm512_load_pd(&bf[1 + j][k]); \
                __m512d d = _mm512_sub_pd(v, vfb); \
                __mmask8 ok = _mm512_cmp_pd_mask(d, vzero, _CMP_GE_OQ) & _mm512_cmp_pd_mask(d, vcap, _CMP_LT_OQ); \
                __m256i ci = _mm512_cvttpd_epi32(d); \
                ok &= _mm512_cmp_pd_mask(d, _mm512_cvtepi32_pd(ci), _CMP_EQ_OQ); \
                if (RF_LIKELY(ok == 0xFF)) { \
                    _mm256_storeu_si256((__m256i *)(fu + c + k), ci); \
                    vmin = _mm256_min_epu32(vmin, ci); \
                    vmax = _mm256_max_epu32(vmax, ci); \
                    uint32_t ti[8]; \
                    _mm256_storeu_si256((__m256i *)ti, ci); \
                    dcnt[ti[0]]++; dcnt[ti[1]]++; dcnt[ti[2]]++; dcnt[ti[3]]++; \
                    dcnt[ti[4]]++; dcnt[ti[5]]++; dcnt[ti[6]]++; dcnt[ti[7]]++; \
                    if (SEP) { \
                        dpos[ti[0]] += ynz[k];     dpos[ti[1]] += ynz[k + 1]; dpos[ti[2]] += ynz[k + 2]; dpos[ti[3]] += ynz[k + 3]; \
                        dpos[ti[4]] += ynz[k + 4]; dpos[ti[5]] += ynz[k + 5]; dpos[ti[6]] += ynz[k + 6]; dpos[ti[7]] += ynz[k + 7]; \
                    } \
                } else { \
                    uint32_t tmp_mn[4]; \
                    __m128i mn128 = _mm_min_epu32(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1)); \
                    _mm_storeu_si128((__m128i *)tmp_mn, mn128); \
                    uint32_t dmn = tmp_mn[0]; \
                    if (tmp_mn[1] < dmn) dmn = tmp_mn[1]; \
                    if (tmp_mn[2] < dmn) dmn = tmp_mn[2]; \
                    if (tmp_mn[3] < dmn) dmn = tmp_mn[3]; \
                    __m128i mx128 = _mm_max_epu32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1)); \
                    _mm_storeu_si128((__m128i *)tmp_mn, mx128); \
                    uint32_t dmx = tmp_mn[0]; \
                    if (tmp_mn[1] > dmx) dmx = tmp_mn[1]; \
                    if (tmp_mn[2] > dmx) dmx = tmp_mn[2]; \
                    if (tmp_mn[3] > dmx) dmx = tmp_mn[3]; \
                    m2->dmin = dmn; m2->dmax = dmx; \
                    for (int t = 0; t < 8; t++) { \
                        rf_m2_scalar_val(bf[1 + j][k + t], SEP, (SEP) ? ynz[k + t] : 0, fbit, &fu[c + k + t], m2, &fault); \
                    } \
                    vmin = _mm256_set1_epi32((int)m2->dmin); \
                    vmax = _mm256_set1_epi32((int)m2->dmax); \
                } \
            } \
            if (k < nb) { \
                uint32_t tmp_mn[4]; \
                __m128i mn128 = _mm_min_epu32(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1)); \
                _mm_storeu_si128((__m128i *)tmp_mn, mn128); \
                uint32_t dmn = tmp_mn[0]; \
                if (tmp_mn[1] < dmn) dmn = tmp_mn[1]; \
                if (tmp_mn[2] < dmn) dmn = tmp_mn[2]; \
                if (tmp_mn[3] < dmn) dmn = tmp_mn[3]; \
                __m128i mx128 = _mm_max_epu32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1)); \
                _mm_storeu_si128((__m128i *)tmp_mn, mx128); \
                uint32_t dmx = tmp_mn[0]; \
                if (tmp_mn[1] > dmx) dmx = tmp_mn[1]; \
                if (tmp_mn[2] > dmx) dmx = tmp_mn[2]; \
                if (tmp_mn[3] > dmx) dmx = tmp_mn[3]; \
                m2->dmin = dmn; m2->dmax = dmx; \
                for (; k < nb; k++) { \
                    rf_m2_scalar_val(bf[1 + j][k], SEP, (SEP) ? ynz[k] : 0, fbit, &fu[c + k], m2, &fault); \
                } \
                vmin = _mm256_set1_epi32((int)m2->dmin); \
                vmax = _mm256_set1_epi32((int)m2->dmax); \
            } \
            if (j == 0) { vmin1 = vmin; vmax1 = vmax; } \
            else if (j == 1) { vmin2 = vmin; vmax2 = vmax; } \
            else { vmin3 = vmin; vmax3 = vmax; } \
        } \
        c += nb; \
        o_base += nb; \
        if (sums_ok && (c & 65535) == 0) { \
            RF_ALIGN64 double stmp[8]; \
            double *sdst = sums4_out + sums_blk * 4U; \
            _mm512_store_pd(stmp, vsy); \
            sdst[0] = s_sy + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
            _mm512_store_pd(stmp, vsy2); \
            sdst[1] = s_sy2 + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
            _mm512_store_pd(stmp, vsx); \
            sdst[2] = s_sx + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
            _mm512_store_pd(stmp, vsx2); \
            sdst[3] = s_sx2 + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
            vsy = vzero; vsy2 = vzero; vsx = vzero; vsx2 = vzero; \
            s_sy = 0.0; s_sy2 = 0.0; s_sx = 0.0; s_sx2 = 0.0; \
            sums_blk++; \
        } \
    } \
    for (int j = 0; j < (NF) - 1; j++) { \
        __m256i vmn = (j == 0) ? vmin1 : ((j == 1) ? vmin2 : vmin3); \
        __m256i vmx = (j == 0) ? vmax1 : ((j == 1) ? vmax2 : vmax3); \
        uint32_t tmp[4]; \
        _mm_storeu_si128((__m128i *)tmp, _mm_min_epu32(_mm256_castsi256_si128(vmn), _mm256_extracti128_si256(vmn, 1))); \
        uint32_t dmn = tmp[0]; \
        if (tmp[1] < dmn) dmn = tmp[1]; \
        if (tmp[2] < dmn) dmn = tmp[2]; \
        if (tmp[3] < dmn) dmn = tmp[3]; \
        _mm_storeu_si128((__m128i *)tmp, _mm_max_epu32(_mm256_castsi256_si128(vmx), _mm256_extracti128_si256(vmx, 1))); \
        uint32_t dmx = tmp[0]; \
        if (tmp[1] > dmx) dmx = tmp[1]; \
        if (tmp[2] > dmx) dmx = tmp[2]; \
        if (tmp[3] > dmx) dmx = tmp[3]; \
        m2s[j].dmin = dmn; \
        m2s[j].dmax = dmx; \
    } \
    if (sums4_out != NULL) { \
        if (sums_ok) { \
            if ((c & 65535) != 0) { \
                RF_ALIGN64 double stmp[8]; \
                double *sdst = sums4_out + sums_blk * 4U; \
                _mm512_store_pd(stmp, vsy); \
                sdst[0] = s_sy + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
                _mm512_store_pd(stmp, vsy2); \
                sdst[1] = s_sy2 + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
                _mm512_store_pd(stmp, vsx); \
                sdst[2] = s_sx + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
                _mm512_store_pd(stmp, vsx2); \
                sdst[3] = s_sx2 + ((stmp[0] + stmp[1]) + (stmp[2] + stmp[3])) + ((stmp[4] + stmp[5]) + (stmp[6] + stmp[7])); \
            } \
        } else { \
            sums4_out[0] = NAN; \
        } \
    } \
    if (use_nt) _mm_sfence(); \
    *st0 = st; \
    *miss_out = miss; \
    *fault_out = fault; \
    *any_neg_out = any_neg; \
    return c; \
}

#define RF_DEFINE_FUSED_LEAF_AVX2(NAME, NF, NB, SEP) \
static RF_NOINLINE __attribute__((target("avx2,fma,popcnt"))) int NAME##_avx2( \
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons, \
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0, \
    rf_m2_state *m2s, const int *bv_in, double *block, uint8_t *y_flags_out, \
    long long *miss_out, uint64_t *fault_out, int *any_neg_out, double *sums4_out \
) { \
    int bv[16]; \
    for (int j = 0; j < (NB); j++) bv[j] = bv_in[j]; \
    RF_ALIGN32 double bf[4][64]; \
    RF_ALIGN32 double bmod[64 * 16]; \
    RF_ALIGN32 uint32_t b0[64]; \
    RF_ALIGN32 uint32_t bm[64]; \
    const int use_nt = (((NB) >= 4) && (((long long)o2 - (long long)o1 + 1LL) * (long long)(NB) >= 400000LL)) \
        || (((NB) == 2) && (((long long)o2 - (long long)o1 + 1LL) * (long long)(NB) >= 1000000LL)); \
    const __m256d vmv = _mm256_set1_pd(mv); \
    const __m256d vzero = _mm256_setzero_pd(); \
    const __m256d vfb0 = _mm256_set1_pd(fb0); \
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0); \
    const __m256d vall1 = _mm256_castsi256_pd(_mm256_set1_epi32(-1)); \
    int sums_ok = (SEP) && ((NB) == 2) && (sums4_out != NULL); \
    size_t sums_blk = 0; (void)sums_blk; \
    __m256d vsy = vzero, vsy2 = vzero, vsx = vzero, vsx2 = vzero; \
    double s_sy = 0.0, s_sy2 = 0.0, s_sx = 0.0, s_sx2 = 0.0; \
    (void)vsy; (void)vsy2; (void)vsx; (void)vsx2; \
    (void)s_sy; (void)s_sy2; (void)s_sx; (void)s_sx2; \
    __m128i vmin1 = _mm_set1_epi32((int)m2s[0].dmin), vmax1 = _mm_set1_epi32((int)m2s[0].dmax); \
    __m128i vmin2 = ((NF) >= 3) ? _mm_set1_epi32((int)m2s[1].dmin) : _mm_setzero_si128(); \
    __m128i vmax2 = ((NF) >= 3) ? _mm_set1_epi32((int)m2s[1].dmax) : _mm_setzero_si128(); \
    __m128i vmin3 = ((NF) >= 4) ? _mm_set1_epi32((int)m2s[2].dmin) : _mm_setzero_si128(); \
    __m128i vmax3 = ((NF) >= 4) ? _mm_set1_epi32((int)m2s[2].dmax) : _mm_setzero_si128(); \
    const int fv1 = ((NF) >= 2) ? m2s[0].var : 0; \
    const int fv2 = ((NF) >= 3) ? m2s[1].var : 0; \
    const int fv3 = ((NF) >= 4) ? m2s[2].var : 0; \
    rf_m1_state st = *st0; \
    long long miss = *miss_out; \
    uint64_t fault = *fault_out; \
    int any_neg = *any_neg_out; \
    int c = 0; \
    for (int o_base = o1; o_base <= o2; ) { \
        int rem = o2 - o_base + 1; \
        int nb = (rem > 64) ? 64 : rem; \
        double *row_base = block + (size_t)c * (size_t)(NB); \
        double *work_base = use_nt ? bmod : row_base; \
        ST_retcode err_rc; \
        RF_LEAF_GATHER_CACHED(vdata, o_base, nb, NF, NB, fv0, fv1, fv2, fv3, bv, bf, work_base, err_rc); \
        if (RF_UNLIKELY(err_rc != 0)) { \
            if (use_nt) _mm_sfence(); \
            *miss_out = miss; *fault_out = fault; *any_neg_out = any_neg; *st0 = st; \
            return rf_find_vdata_error(vdata, o_base, nb, fv0, NF, m2s, bv, NB, SEP); \
        } \
        int any_miss = 0; \
        uint8_t ynz[64]; \
        uint64_t ynz_bits = 0ULL; \
        (void)ynz_bits; \
        if (RF_LIKELY((SEP) && ((NB) == 2) && (nb == 64))) { \
            __m256d macc = vzero; \
            for (int k = 0; k < 64; k += 4) { \
                for (int f = 0; f < (NF); f++) { \
                    __m256d v = _mm256_load_pd(&bf[f][k]); \
                    macc = _mm256_or_pd(macc, _mm256_cmp_pd(v, vmv, _CMP_GE_OQ)); \
                } \
            } \
            any_miss = (_mm256_movemask_pd(macc) != 0); \
            if (RF_LIKELY(!any_miss)) { \
                __m256d vsy_s = vsy, vsy2_s = vsy2, vsx_s = vsx, vsx2_s = vsx2; \
                __m256d macc_mod = vzero; \
                __m256d neg_acc = vzero; \
                for (int k = 0; k < 64; k += 4) { \
                    __m256d v0 = _mm256_loadu_pd(work_base + (size_t)k * 2U); \
                    __m256d v1 = _mm256_loadu_pd(work_base + (size_t)k * 2U + 4U); \
                    macc_mod = _mm256_or_pd(macc_mod, _mm256_or_pd(_mm256_cmp_pd(v0, vmv, _CMP_GE_OQ), _mm256_cmp_pd(v1, vmv, _CMP_GE_OQ))); \
                    __m256d vy = _mm256_permute4x64_pd(_mm256_unpacklo_pd(v0, v1), 0xD8); \
                    if (sums_ok) { \
                        __m256d vx = _mm256_unpackhi_pd(v0, v1); \
                        vsy = _mm256_add_pd(vsy, vy); \
                        vsy2 = _mm256_fmadd_pd(vy, vy, vsy2); \
                        vsx = _mm256_add_pd(vsx, vx); \
                        vsx2 = _mm256_fmadd_pd(vx, vx, vsx2); \
                    } \
                    neg_acc = _mm256_or_pd(neg_acc, _mm256_cmp_pd(vy, vzero, _CMP_LT_OQ)); \
                    uint32_t nz_m = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(vy, vzero, _CMP_NEQ_OQ)); \
                    uint32_t nz_b = rf_mask4_to_bytes(nz_m); \
                    memcpy(ynz + k, &nz_b, 4); \
                    memcpy(y_flags_out + c + k, &nz_b, 4); \
                    ynz_bits |= ((uint64_t)nz_m) << k; \
                } \
                if (RF_UNLIKELY(_mm256_movemask_pd(macc_mod) != 0)) { \
                    vsy = vsy_s; vsy2 = vsy2_s; vsx = vsx_s; vsx2 = vsx2_s; \
                    any_miss = 1; \
                } else if (RF_UNLIKELY(_mm256_movemask_pd(neg_acc) != 0)) { \
                    any_neg = 1; \
                    for (int k = 0; k < 64; k++) { \
                        if (work_base[(size_t)k * 2U] < 0.0) y_flags_out[c + k] = 2; \
                    } \
                } \
            } \
        } else { \
            __m256d macc = vzero; \
            int k = 0; \
            for (; k + 4 <= nb; k += 4) { \
                for (int f = 0; f < (NF); f++) { \
                    __m256d v = _mm256_load_pd(&bf[f][k]); \
                    macc = _mm256_or_pd(macc, _mm256_cmp_pd(v, vmv, _CMP_GE_OQ)); \
                } \
            } \
            for (; k < nb; k++) { \
                for (int f = 0; f < (NF); f++) any_miss |= (bf[f][k] >= mv); \
            } \
            int tot_dbl = nb * (NB); \
            int i = 0; \
            for (; i + 4 <= tot_dbl; i += 4) { \
                __m256d v = _mm256_loadu_pd(work_base + i); \
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(v, vmv, _CMP_GE_OQ)); \
            } \
            for (; i < tot_dbl; i++) any_miss |= (work_base[i] >= mv); \
            any_miss |= (_mm256_movemask_pd(macc) != 0); \
        } \
        if (RF_UNLIKELY(any_miss)) { \
            sums_ok = 0; \
            rf_process_miss_batch(NF, NB, SEP, mv, drop_singletons, bf, work_base, fb0, fu0, &st, m2s, nb, c, y_flags_out, &miss, &fault, &any_neg); \
            if (use_nt) rf_stream_copy_f64(row_base, bmod, nb * (NB)); \
            if ((NF) >= 2) { \
                vmin1 = _mm_min_epu32(vmin1, _mm_set1_epi32((int)m2s[0].dmin)); \
                vmax1 = _mm_max_epu32(vmax1, _mm_set1_epi32((int)m2s[0].dmax)); \
            } \
            if ((NF) >= 3) { \
                vmin2 = _mm_min_epu32(vmin2, _mm_set1_epi32((int)m2s[1].dmin)); \
                vmax2 = _mm_max_epu32(vmax2, _mm_set1_epi32((int)m2s[1].dmax)); \
            } \
            if ((NF) >= 4) { \
                vmin3 = _mm_min_epu32(vmin3, _mm_set1_epi32((int)m2s[2].dmin)); \
                vmax3 = _mm_max_epu32(vmax3, _mm_set1_epi32((int)m2s[2].dmax)); \
            } \
            c += nb; \
            o_base += nb; \
            continue; \
        } \
        if ((SEP) && !((NB) == 2 && (nb == 64))) { \
            if ((NB) == 2) { \
                int k = 0; \
                for (; k + 4 <= nb; k += 4) { \
                    __m256d v0 = _mm256_loadu_pd(work_base + (size_t)k * 2U); \
                    __m256d v1 = _mm256_loadu_pd(work_base + (size_t)k * 2U + 4U); \
                    __m256d vy = _mm256_permute4x64_pd(_mm256_unpacklo_pd(v0, v1), 0xD8); \
                    if (sums_ok) { \
                        __m256d vx = _mm256_unpackhi_pd(v0, v1); \
                        vsy = _mm256_add_pd(vsy, vy); \
                        vsy2 = _mm256_fmadd_pd(vy, vy, vsy2); \
                        vsx = _mm256_add_pd(vsx, vx); \
                        vsx2 = _mm256_fmadd_pd(vx, vx, vsx2); \
                    } \
                    uint32_t nz_m = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(vy, vzero, _CMP_NEQ_OQ)); \
                    uint32_t neg_m = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(vy, vzero, _CMP_LT_OQ)); \
                    uint32_t nz_b = rf_mask4_to_bytes(nz_m); \
                    uint32_t fl_b = nz_b; \
                    if (RF_UNLIKELY(neg_m != 0U)) { \
                        any_neg = 1; \
                        fl_b = nz_b + rf_mask4_to_bytes(neg_m); \
                    } \
                    memcpy(ynz + k, &nz_b, 4); \
                    memcpy(y_flags_out + c + k, &fl_b, 4); \
                    ynz_bits |= ((uint64_t)nz_m) << k; \
                } \
                for (; k < nb; k++) { \
                    double yv = work_base[(size_t)k * 2U]; \
                    if (sums_ok) { \
                        double xv = work_base[(size_t)k * 2U + 1U]; \
                        s_sy += yv; s_sy2 += yv * yv; s_sx += xv; s_sx2 += xv * xv; \
                    } \
                    if (RF_UNLIKELY(yv < 0.0)) any_neg = 1; \
                    uint8_t nz = (uint8_t)(yv != 0.0); \
                    ynz[k] = nz; \
                    ynz_bits |= ((uint64_t)nz) << k; \
                    y_flags_out[c + k] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2); \
                } \
            } else { \
                for (int k = 0; k < nb; k++) { \
                    double yv = work_base[(size_t)k * (size_t)(NB)]; \
                    if (RF_UNLIKELY(yv < 0.0)) any_neg = 1; \
                    uint8_t nz = (uint8_t)(yv != 0.0); \
                    ynz[k] = nz; \
                    ynz_bits |= ((uint64_t)nz) << k; \
                    y_flags_out[c + k] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2); \
                } \
            } \
        } \
        if (use_nt) rf_stream_copy_f64(row_base, bmod, nb * (NB)); \
        if (RF_LIKELY(nb == 64)) { \
            __m256d ok_all = vall1; \
            for (int k = 0; k < 64; k += 4) { \
                __m256d v = _mm256_load_pd(&bf[0][k]); \
                __m256d d = _mm256_sub_pd(v, vfb0); \
                __m256d ok = _mm256_and_pd(_mm256_cmp_pd(d, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d, vmax_i32, _CMP_LT_OQ)); \
                __m128i ci = _mm256_cvttpd_epi32(d); \
                ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, _mm256_cvtepi32_pd(ci), _CMP_EQ_OQ)); \
                ok_all = _mm256_and_pd(ok_all, ok); \
                _mm_store_si128((__m128i *)(b0 + k), ci); \
                _mm_storeu_si128((__m128i *)(fu0 + c + k), ci); \
            } \
            if (RF_LIKELY(_mm256_movemask_pd(ok_all) == 0xF)) { \
                for (int k = 0; k < 64; k += 4) { \
                    __m128i ci = _mm_load_si128((const __m128i *)(b0 + k)); \
                    if (RF_LIKELY(st.hc && st.cc <= 2147483647ULL && _mm_movemask_epi8(_mm_cmpeq_epi32(ci, _mm_set1_epi32((int)st.cc))) == 0xFFFF)) { \
                        st.cn += 4ULL; \
                        if (SEP) st.cp += (uint64_t)__builtin_popcount((unsigned)((ynz_bits >> k) & 0xFU)); \
                    } else { \
                        rf_m1_update_code(b0[k], SEP, drop_singletons, (SEP) ? ynz[k] : 0, &st, &fault); \
                        rf_m1_update_code(b0[k + 1], SEP, drop_singletons, (SEP) ? ynz[k + 1] : 0, &st, &fault); \
                        rf_m1_update_code(b0[k + 2], SEP, drop_singletons, (SEP) ? ynz[k + 2] : 0, &st, &fault); \
                        rf_m1_update_code(b0[k + 3], SEP, drop_singletons, (SEP) ? ynz[k + 3] : 0, &st, &fault); \
                    } \
                } \
            } else { \
                for (int k = 0; k < 64; k++) { \
                    rf_m1_scalar_val(bf[0][k], fb0, SEP, drop_singletons, (SEP) ? ynz[k] : 0, &fu0[c + k], &st, &fault); \
                } \
            } \
        } else { \
            int k = 0; \
            for (; k + 4 <= nb; k += 4) { \
                __m256d v = _mm256_load_pd(&bf[0][k]); \
                __m256d d = _mm256_sub_pd(v, vfb0); \
                __m256d ok = _mm256_and_pd(_mm256_cmp_pd(d, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d, vmax_i32, _CMP_LT_OQ)); \
                __m128i ci = _mm256_cvttpd_epi32(d); \
                ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, _mm256_cvtepi32_pd(ci), _CMP_EQ_OQ)); \
                if (RF_LIKELY(_mm256_movemask_pd(ok) == 0xF)) { \
                    _mm_storeu_si128((__m128i *)(fu0 + c + k), ci); \
                    if (RF_LIKELY(st.hc && st.cc <= 2147483647ULL && _mm_movemask_epi8(_mm_cmpeq_epi32(ci, _mm_set1_epi32((int)st.cc))) == 0xFFFF)) { \
                        st.cn += 4ULL; \
                        if (SEP) st.cp += (uint64_t)__builtin_popcount((unsigned)((ynz_bits >> k) & 0xFU)); \
                    } else { \
                        uint32_t c0 = (uint32_t)_mm_cvtsi128_si32(ci); \
                        uint32_t c1 = (uint32_t)_mm_extract_epi32(ci, 1); \
                        uint32_t c2 = (uint32_t)_mm_extract_epi32(ci, 2); \
                        uint32_t c3 = (uint32_t)_mm_extract_epi32(ci, 3); \
                        rf_m1_update_code(c0, SEP, drop_singletons, (SEP) ? ynz[k] : 0, &st, &fault); \
                        rf_m1_update_code(c1, SEP, drop_singletons, (SEP) ? ynz[k + 1] : 0, &st, &fault); \
                        rf_m1_update_code(c2, SEP, drop_singletons, (SEP) ? ynz[k + 2] : 0, &st, &fault); \
                        rf_m1_update_code(c3, SEP, drop_singletons, (SEP) ? ynz[k + 3] : 0, &st, &fault); \
                    } \
                } else { \
                    for (int t = 0; t < 4; t++) { \
                        rf_m1_scalar_val(bf[0][k + t], fb0, SEP, drop_singletons, (SEP) ? ynz[k + t] : 0, &fu0[c + k + t], &st, &fault); \
                    } \
                } \
            } \
            for (; k < nb; k++) { \
                rf_m1_scalar_val(bf[0][k], fb0, SEP, drop_singletons, (SEP) ? ynz[k] : 0, &fu0[c + k], &st, &fault); \
            } \
        } \
        for (int j = 0; j < (NF) - 1; j++) { \
            rf_m2_state *const m2 = &m2s[j]; \
            const __m256d vfb = _mm256_set1_pd(m2->fb); \
            const __m256d vcap = _mm256_set1_pd(m2->capd); \
            uint32_t *const fu = m2->fu; \
            uint32_t *const dcnt = m2->dcnt; \
            uint32_t *const dpos = m2->dpos; \
            const uint64_t fbit = 2ULL << j; \
            __m128i vmin = (j == 0) ? vmin1 : ((j == 1) ? vmin2 : vmin3); \
            __m128i vmax = (j == 0) ? vmax1 : ((j == 1) ? vmax2 : vmax3); \
            if (RF_LIKELY(nb == 64)) { \
                __m128i vmin_s = vmin, vmax_s = vmax; \
                __m256d ok_all = vall1; \
                for (int k = 0; k < 64; k += 4) { \
                    __m256d v = _mm256_load_pd(&bf[1 + j][k]); \
                    __m256d d = _mm256_sub_pd(v, vfb); \
                    __m256d ok = _mm256_and_pd(_mm256_cmp_pd(d, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d, vcap, _CMP_LT_OQ)); \
                    __m128i ci = _mm256_cvttpd_epi32(d); \
                    ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, _mm256_cvtepi32_pd(ci), _CMP_EQ_OQ)); \
                    ok_all = _mm256_and_pd(ok_all, ok); \
                    _mm_store_si128((__m128i *)(bm + k), ci); \
                    _mm_storeu_si128((__m128i *)(fu + c + k), ci); \
                    vmin = _mm_min_epu32(vmin, ci); \
                    vmax = _mm_max_epu32(vmax, ci); \
                } \
                if (RF_LIKELY(_mm256_movemask_pd(ok_all) == 0xF)) { \
                    if (m2->capd > 65536.0) { \
                        int t = 0; \
                        for (; t < 48; t++) { \
                            uint32_t pf = bm[t + 16]; \
                            _mm_prefetch((const char *)&dcnt[pf], _MM_HINT_T0); \
                            if (SEP) _mm_prefetch((const char *)&dpos[pf], _MM_HINT_T0); \
                            uint32_t idx = bm[t]; \
                            dcnt[idx]++; \
                            if (SEP) dpos[idx] += ynz[t]; \
                        } \
                        for (; t < 64; t++) { \
                            uint32_t idx = bm[t]; \
                            dcnt[idx]++; \
                            if (SEP) dpos[idx] += ynz[t]; \
                        } \
                    } else { \
                        for (int t = 0; t < 64; t += 4) { \
                            uint32_t i0 = bm[t], i1 = bm[t + 1], i2 = bm[t + 2], i3 = bm[t + 3]; \
                            dcnt[i0]++; dcnt[i1]++; dcnt[i2]++; dcnt[i3]++; \
                            if (SEP) { \
                                dpos[i0] += ynz[t]; dpos[i1] += ynz[t + 1]; \
                                dpos[i2] += ynz[t + 2]; dpos[i3] += ynz[t + 3]; \
                            } \
                        } \
                    } \
                } else { \
                    uint32_t tmp_mn[4]; \
                    _mm_storeu_si128((__m128i *)tmp_mn, vmin_s); \
                    uint32_t dmn = tmp_mn[0]; \
                    if (tmp_mn[1] < dmn) dmn = tmp_mn[1]; \
                    if (tmp_mn[2] < dmn) dmn = tmp_mn[2]; \
                    if (tmp_mn[3] < dmn) dmn = tmp_mn[3]; \
                    _mm_storeu_si128((__m128i *)tmp_mn, vmax_s); \
                    uint32_t dmx = tmp_mn[0]; \
                    if (tmp_mn[1] > dmx) dmx = tmp_mn[1]; \
                    if (tmp_mn[2] > dmx) dmx = tmp_mn[2]; \
                    if (tmp_mn[3] > dmx) dmx = tmp_mn[3]; \
                    m2->dmin = dmn; m2->dmax = dmx; \
                    for (int k = 0; k < 64; k++) { \
                        rf_m2_scalar_val(bf[1 + j][k], SEP, (SEP) ? ynz[k] : 0, fbit, &fu[c + k], m2, &fault); \
                    } \
                    vmin = _mm_set1_epi32((int)m2->dmin); \
                    vmax = _mm_set1_epi32((int)m2->dmax); \
                } \
            } else { \
                int fast_ok = 1; \
                int k = 0; \
                for (; k + 4 <= nb; k += 4) { \
                    __m256d v = _mm256_load_pd(&bf[1 + j][k]); \
                    __m256d d = _mm256_sub_pd(v, vfb); \
                    __m256d ok = _mm256_and_pd(_mm256_cmp_pd(d, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d, vcap, _CMP_LT_OQ)); \
                    __m128i ci = _mm256_cvttpd_epi32(d); \
                    ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, _mm256_cvtepi32_pd(ci), _CMP_EQ_OQ)); \
                    if (RF_LIKELY(_mm256_movemask_pd(ok) == 0xF)) { \
                        _mm_storeu_si128((__m128i *)(fu + c + k), ci); \
                        vmin = _mm_min_epu32(vmin, ci); \
                        vmax = _mm_max_epu32(vmax, ci); \
                        if (RF_UNLIKELY(!fast_ok)) { \
                            for (int t = 0; t < 4; t++) { \
                                uint32_t idx = fu[c + k + t]; \
                                dcnt[idx]++; \
                                if (SEP) dpos[idx] += ynz[k + t]; \
                            } \
                        } \
                    } else { \
                        if (fast_ok) { \
                            for (int t = 0; t < k; t++) { \
                                uint32_t idx = fu[c + t]; \
                                dcnt[idx]++; \
                                if (SEP) dpos[idx] += ynz[t]; \
                            } \
                            fast_ok = 0; \
                        } \
                        uint32_t tmp_mn[4]; \
                        _mm_storeu_si128((__m128i *)tmp_mn, vmin); \
                        uint32_t dmn = tmp_mn[0]; \
                        if (tmp_mn[1] < dmn) dmn = tmp_mn[1]; \
                        if (tmp_mn[2] < dmn) dmn = tmp_mn[2]; \
                        if (tmp_mn[3] < dmn) dmn = tmp_mn[3]; \
                        _mm_storeu_si128((__m128i *)tmp_mn, vmax); \
                        uint32_t dmx = tmp_mn[0]; \
                        if (tmp_mn[1] > dmx) dmx = tmp_mn[1]; \
                        if (tmp_mn[2] > dmx) dmx = tmp_mn[2]; \
                        if (tmp_mn[3] > dmx) dmx = tmp_mn[3]; \
                        m2->dmin = dmn; m2->dmax = dmx; \
                        for (int t = 0; t < 4; t++) { \
                            rf_m2_scalar_val(bf[1 + j][k + t], SEP, (SEP) ? ynz[k + t] : 0, fbit, &fu[c + k + t], m2, &fault); \
                        } \
                        vmin = _mm_set1_epi32((int)m2->dmin); \
                        vmax = _mm_set1_epi32((int)m2->dmax); \
                    } \
                } \
                if (RF_LIKELY(fast_ok)) { \
                    const uint32_t * restrict fup = fu + c; \
                    for (int t = 0; t < k; t++) { \
                        uint32_t idx = fup[t]; \
                        dcnt[idx]++; \
                        if (SEP) dpos[idx] += ynz[t]; \
                    } \
                } \
                if (k < nb) { \
                    uint32_t tmp_mn[4]; \
                    _mm_storeu_si128((__m128i *)tmp_mn, vmin); \
                    uint32_t dmn = tmp_mn[0]; \
                    if (tmp_mn[1] < dmn) dmn = tmp_mn[1]; \
                    if (tmp_mn[2] < dmn) dmn = tmp_mn[2]; \
                    if (tmp_mn[3] < dmn) dmn = tmp_mn[3]; \
                    _mm_storeu_si128((__m128i *)tmp_mn, vmax); \
                    uint32_t dmx = tmp_mn[0]; \
                    if (tmp_mn[1] > dmx) dmx = tmp_mn[1]; \
                    if (tmp_mn[2] > dmx) dmx = tmp_mn[2]; \
                    if (tmp_mn[3] > dmx) dmx = tmp_mn[3]; \
                    m2->dmin = dmn; m2->dmax = dmx; \
                    for (; k < nb; k++) { \
                        rf_m2_scalar_val(bf[1 + j][k], SEP, (SEP) ? ynz[k] : 0, fbit, &fu[c + k], m2, &fault); \
                    } \
                    vmin = _mm_set1_epi32((int)m2->dmin); \
                    vmax = _mm_set1_epi32((int)m2->dmax); \
                } \
            } \
            if (j == 0) { vmin1 = vmin; vmax1 = vmax; } \
            else if (j == 1) { vmin2 = vmin; vmax2 = vmax; } \
            else { vmin3 = vmin; vmax3 = vmax; } \
        } \
        c += nb; \
        o_base += nb; \
        if (sums_ok && (c & 65535) == 0) { \
            RF_ALIGN32 double stmp[4]; \
            double *sdst = sums4_out + sums_blk * 4U; \
            _mm256_store_pd(stmp, vsy); \
            sdst[0] = s_sy + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
            _mm256_store_pd(stmp, vsy2); \
            sdst[1] = s_sy2 + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
            _mm256_store_pd(stmp, vsx); \
            sdst[2] = s_sx + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
            _mm256_store_pd(stmp, vsx2); \
            sdst[3] = s_sx2 + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
            vsy = vzero; vsy2 = vzero; vsx = vzero; vsx2 = vzero; \
            s_sy = 0.0; s_sy2 = 0.0; s_sx = 0.0; s_sx2 = 0.0; \
            sums_blk++; \
        } \
    } \
    for (int j = 0; j < (NF) - 1; j++) { \
        uint32_t tmp[4]; \
        _mm_storeu_si128((__m128i *)tmp, (j == 0) ? vmin1 : ((j == 1) ? vmin2 : vmin3)); \
        uint32_t dmn = tmp[0]; \
        if (tmp[1] < dmn) dmn = tmp[1]; \
        if (tmp[2] < dmn) dmn = tmp[2]; \
        if (tmp[3] < dmn) dmn = tmp[3]; \
        _mm_storeu_si128((__m128i *)tmp, (j == 0) ? vmax1 : ((j == 1) ? vmax2 : vmax3)); \
        uint32_t dmx = tmp[0]; \
        if (tmp[1] > dmx) dmx = tmp[1]; \
        if (tmp[2] > dmx) dmx = tmp[2]; \
        if (tmp[3] > dmx) dmx = tmp[3]; \
        m2s[j].dmin = dmn; \
        m2s[j].dmax = dmx; \
    } \
    if (sums4_out != NULL) { \
        if (sums_ok) { \
            if ((c & 65535) != 0) { \
                RF_ALIGN32 double stmp[4]; \
                double *sdst = sums4_out + sums_blk * 4U; \
                _mm256_store_pd(stmp, vsy); \
                sdst[0] = s_sy + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
                _mm256_store_pd(stmp, vsy2); \
                sdst[1] = s_sy2 + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
                _mm256_store_pd(stmp, vsx); \
                sdst[2] = s_sx + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
                _mm256_store_pd(stmp, vsx2); \
                sdst[3] = s_sx2 + (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]); \
            } \
        } else { \
            sums4_out[0] = NAN; \
        } \
    } \
    if (use_nt) _mm_sfence(); \
    *st0 = st; \
    *miss_out = miss; \
    *fault_out = fault; \
    *any_neg_out = any_neg; \
    return c; \
}
#endif

#define RF_DEFINE_FUSED_LEAF_SCALAR(NAME, NF, NB, SEP) \
static RF_NOINLINE int NAME##_scalar( \
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons, \
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0, \
    rf_m2_state *m2s, const int *bv_in, double *block, uint8_t *y_flags_out, \
    long long *miss_out, uint64_t *fault_out, int *any_neg_out, double *sums4_out \
) { \
    int bv[16]; \
    for (int j = 0; j < (NB); j++) bv[j] = bv_in[j]; \
    RF_ALIGN32 double bf[4][64]; \
    rf_m1_state st = *st0; \
    long long miss = *miss_out; \
    uint64_t fault = *fault_out; \
    int any_neg = *any_neg_out; \
    int sums_ok = (SEP) && ((NB) == 2) && (sums4_out != NULL); \
    size_t sums_blk = 0; (void)sums_blk; \
    double s_sy = 0.0, s_sy2 = 0.0, s_sx = 0.0, s_sx2 = 0.0; \
    (void)s_sy; (void)s_sy2; (void)s_sx; (void)s_sx2; \
    int c = 0; \
    for (int o_base = o1; o_base <= o2; ) { \
        int rem = o2 - o_base + 1; \
        int nb = (rem > 64) ? 64 : rem; \
        double *row_base = block + (size_t)c * (size_t)(NB); \
        ST_retcode err_rc; \
        RF_LEAF_GATHER(vdata, o_base, nb, NF, NB, fv0, m2s, bv, bf, row_base, err_rc); \
        if (RF_UNLIKELY(err_rc != 0)) { \
            *miss_out = miss; *fault_out = fault; *any_neg_out = any_neg; *st0 = st; \
            return rf_find_vdata_error(vdata, o_base, nb, fv0, NF, m2s, bv, NB, SEP); \
        } \
        int any_miss = 0; \
        for (int k = 0; k < nb; k++) { \
            for (int f = 0; f < (NF); f++) any_miss |= (bf[f][k] >= mv); \
        } \
        for (int i = 0; i < nb * (NB); i++) any_miss |= (row_base[i] >= mv); \
        if (RF_UNLIKELY(any_miss)) { \
            sums_ok = 0; \
            rf_process_miss_batch(NF, NB, SEP, mv, drop_singletons, bf, row_base, fb0, fu0, &st, m2s, nb, c, y_flags_out, &miss, &fault, &any_neg); \
            c += nb; \
            o_base += nb; \
            continue; \
        } \
        uint8_t ynz[64]; \
        if (SEP) { \
            for (int k = 0; k < nb; k++) { \
                double yv = row_base[(size_t)k * (size_t)(NB)]; \
                if (sums_ok) { \
                    double xv = row_base[(size_t)k * 2U + 1U]; \
                    s_sy += yv; s_sy2 += yv * yv; s_sx += xv; s_sx2 += xv * xv; \
                } \
                if (RF_UNLIKELY(yv < 0.0)) any_neg = 1; \
                ynz[k] = (uint8_t)(yv != 0.0); \
                y_flags_out[c + k] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2); \
            } \
        } \
        for (int k = 0; k < nb; k++) { \
            rf_m1_scalar_val(bf[0][k], fb0, SEP, drop_singletons, (SEP) ? ynz[k] : 0, &fu0[c + k], &st, &fault); \
        } \
        for (int j = 0; j < (NF) - 1; j++) { \
            rf_m2_state *const m2 = &m2s[j]; \
            const uint64_t fbit = 2ULL << j; \
            for (int k = 0; k < nb; k++) { \
                rf_m2_scalar_val(bf[1 + j][k], SEP, (SEP) ? ynz[k] : 0, fbit, &m2->fu[c + k], m2, &fault); \
            } \
        } \
        c += nb; \
        o_base += nb; \
        if (sums_ok && (c & 65535) == 0) { \
            double *sdst = sums4_out + sums_blk * 4U; \
            sdst[0] = s_sy; sdst[1] = s_sy2; sdst[2] = s_sx; sdst[3] = s_sx2; \
            s_sy = 0.0; s_sy2 = 0.0; s_sx = 0.0; s_sx2 = 0.0; \
            sums_blk++; \
        } \
    } \
    if (sums4_out != NULL) { \
        if (sums_ok) { \
            if ((c & 65535) != 0) { \
                double *sdst = sums4_out + sums_blk * 4U; \
                sdst[0] = s_sy; sdst[1] = s_sy2; sdst[2] = s_sx; sdst[3] = s_sx2; \
            } \
        } else { \
            sums4_out[0] = NAN; \
        } \
    } \
    *st0 = st; \
    *miss_out = miss; \
    *fault_out = fault; \
    *any_neg_out = any_neg; \
    return c; \
}

#if RF_HAVE_X86_AVX2
#define RF_DEFINE_FUSED_LEAF(NAME, NF, NB, SEP) \
    RF_DEFINE_FUSED_LEAF_AVX512(NAME, NF, NB, SEP) \
    RF_DEFINE_FUSED_LEAF_AVX2(NAME, NF, NB, SEP) \
    RF_DEFINE_FUSED_LEAF_SCALAR(NAME, NF, NB, SEP) \
    static int NAME( \
        ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons, \
        int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0, \
        rf_m2_state *m2s, const int *bv_in, double *block, uint8_t *y_flags_out, \
        long long *miss_out, uint64_t *fault_out, int *any_neg_out, double *sums4_out \
    ) { \
        if (rf_has_avx512()) { \
            return NAME##_avx512(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, bv_in, block, y_flags_out, miss_out, fault_out, any_neg_out, sums4_out); \
        } \
        if (rf_has_avx2()) { \
            return NAME##_avx2(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, bv_in, block, y_flags_out, miss_out, fault_out, any_neg_out, sums4_out); \
        } \
        return NAME##_scalar(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, bv_in, block, y_flags_out, miss_out, fault_out, any_neg_out, sums4_out); \
    }
#else
#define RF_DEFINE_FUSED_LEAF(NAME, NF, NB, SEP) \
    RF_DEFINE_FUSED_LEAF_SCALAR(NAME, NF, NB, SEP) \
    static int NAME( \
        ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons, \
        int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0, \
        rf_m2_state *m2s, const int *bv_in, double *block, uint8_t *y_flags_out, \
        long long *miss_out, uint64_t *fault_out, int *any_neg_out, double *sums4_out \
    ) { \
        return NAME##_scalar(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, bv_in, block, y_flags_out, miss_out, fault_out, any_neg_out, sums4_out); \
    }
#endif

RF_DEFINE_FUSED_LEAF(rf_fused_leaf_2_2_ols, 2, 2, 0)
RF_DEFINE_FUSED_LEAF(rf_fused_leaf_3_2_ols, 3, 2, 0)
RF_DEFINE_FUSED_LEAF(rf_fused_leaf_3_6_ols, 3, 6, 0)
RF_DEFINE_FUSED_LEAF(rf_fused_leaf_3_11_ols, 3, 11, 0)
RF_DEFINE_FUSED_LEAF(rf_fused_leaf_4_2_ols, 4, 2, 0)
RF_DEFINE_FUSED_LEAF(rf_fused_leaf_3_2_sep, 3, 2, 1)
RF_DEFINE_FUSED_LEAF(rf_fused_leaf_3_6_sep, 3, 6, 1)

static RF_NOINLINE int rf_find_vdata_error_e1(
    ST_IIIDp vdata, int o_base, int nb, int fv0, const rf_m2_state *m2s, int ev0, const int *bv
) {
    ST_double tmp;
    for (int k = 0; k < nb; k++) {
        int o = o_base + k;
        ST_retcode rc = vdata(bv[0], o, &tmp);
        if (rc != 0) return -(int)rc;
        rc = vdata(bv[1], o, &tmp);
        if (rc != 0) return -(int)rc;
        rc = vdata(ev0, o, &tmp);
        if (rc != 0) return -(int)rc;
        rc = vdata(fv0, o, &tmp);
        if (rc != 0) return -(int)rc;
        rc = vdata(m2s[0].var, o, &tmp);
        if (rc != 0) return -(int)rc;
        rc = vdata(m2s[1].var, o, &tmp);
        if (rc != 0) return -(int)rc;
    }
    return -198;
}

#if RF_HAVE_X86_AVX2
static RF_NOINLINE __attribute__((target("avx512f,avx512dq,avx512vl,avx2"))) int rf_fused_leaf_3_1e_2_ols_avx512(
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons,
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0,
    rf_m2_state *m2s, int ev0, double *ep0, const int *bv_in, double *block,
    long long *miss_out, uint64_t *fault_out
) {
    const int b0 = bv_in[0], b1 = bv_in[1];
    const int fv1 = m2s[0].var, fv2 = m2s[1].var;
    const int bv[2] = { b0, b1 };
    RF_ALIGN64 double bf[4][64];
    RF_ALIGN64 double be0[64];
    const __m512d vmv = _mm512_set1_pd(mv);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d vfb0 = _mm512_set1_pd(fb0);
    const __m512d vmax_i32 = _mm512_set1_pd(2147483647.0);
    __m256i vmin1 = _mm256_set1_epi32((int)m2s[0].dmin), vmax1 = _mm256_set1_epi32((int)m2s[0].dmax);
    __m256i vmin2 = _mm256_set1_epi32((int)m2s[1].dmin), vmax2 = _mm256_set1_epi32((int)m2s[1].dmax);
    rf_m1_state st = *st0;
    long long miss = *miss_out;
    uint64_t fault = *fault_out;
    int any_neg = 0;
    int c = 0;
    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        double *row_base = block + (size_t)c * 2ULL;
        ST_retcode err_rc = 0;
        {
            double *rp = row_base;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(ev0, o, &be0[k]);
                err_rc |= vdata(fv0, o, &bf[0][k]);
                err_rc |= vdata(fv1, o, &bf[1][k]);
                err_rc |= vdata(fv2, o, &bf[2][k]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            *miss_out = miss; *fault_out = fault; *st0 = st;
            return rf_find_vdata_error_e1(vdata, o_base, nb, fv0, m2s, ev0, bv);
        }
        int any_miss = 0;
        {
            __mmask8 mmask = 0;
            int k = 0;
            for (; k + 8 <= nb; k += 8) {
                mmask |= _mm512_cmp_pd_mask(_mm512_load_pd(&bf[0][k]), vmv, _CMP_GE_OQ);
                mmask |= _mm512_cmp_pd_mask(_mm512_load_pd(&bf[1][k]), vmv, _CMP_GE_OQ);
                mmask |= _mm512_cmp_pd_mask(_mm512_load_pd(&bf[2][k]), vmv, _CMP_GE_OQ);
                mmask |= _mm512_cmp_pd_mask(_mm512_load_pd(&be0[k]), vmv, _CMP_GE_OQ);
            }
            for (; k < nb; k++) {
                any_miss |= (bf[0][k] >= mv) | (bf[1][k] >= mv) | (bf[2][k] >= mv) | (be0[k] >= mv);
            }
            int tot_dbl = nb * 2;
            int i = 0;
            for (; i + 8 <= tot_dbl; i += 8) {
                mmask |= _mm512_cmp_pd_mask(_mm512_loadu_pd(row_base + i), vmv, _CMP_GE_OQ);
            }
            for (; i < tot_dbl; i++) any_miss |= (row_base[i] >= mv);
            any_miss |= (mmask != 0);
        }
        if (RF_UNLIKELY(any_miss)) {
            rf_process_miss_batch(3, 2, 0, mv, drop_singletons, bf, row_base, fb0, fu0, &st, m2s, nb, c, NULL, &miss, &fault, &any_neg);
            for (int k = 0; k < nb; k++) {
                double evv = be0[k];
                if (RF_UNLIKELY(evv >= mv)) {
                    ep0[c + k] = NAN;
                    miss++;
                } else {
                    ep0[c + k] = evv;
                }
            }
            vmin1 = _mm256_min_epu32(vmin1, _mm256_set1_epi32((int)m2s[0].dmin));
            vmax1 = _mm256_max_epu32(vmax1, _mm256_set1_epi32((int)m2s[0].dmax));
            vmin2 = _mm256_min_epu32(vmin2, _mm256_set1_epi32((int)m2s[1].dmin));
            vmax2 = _mm256_max_epu32(vmax2, _mm256_set1_epi32((int)m2s[1].dmax));
            c += nb;
            o_base += nb;
            continue;
        }
        {
            int k = 0;
            for (; k + 8 <= nb; k += 8) {
                _mm512_storeu_pd(ep0 + c + k, _mm512_load_pd(&be0[k]));
            }
            for (; k < nb; k++) {
                ep0[c + k] = be0[k];
            }
        }
        {
            int k = 0;
            for (; k + 8 <= nb; k += 8) {
                __m512d v = _mm512_load_pd(&bf[0][k]);
                __m512d d = _mm512_sub_pd(v, vfb0);
                __mmask8 ok = _mm512_cmp_pd_mask(d, vzero, _CMP_GE_OQ) & _mm512_cmp_pd_mask(d, vmax_i32, _CMP_LT_OQ);
                __m256i ci = _mm512_cvttpd_epi32(d);
                ok &= _mm512_cmp_pd_mask(d, _mm512_cvtepi32_pd(ci), _CMP_EQ_OQ);
                if (RF_LIKELY(ok == 0xFF)) {
                    _mm256_storeu_si256((__m256i *)(fu0 + c + k), ci);
                    if (RF_LIKELY(st.hc && st.cc <= 2147483647ULL && _mm256_cmpeq_epi32_mask(ci, _mm256_set1_epi32((int)st.cc)) == 0xFF)) {
                        st.cn += 8ULL;
                    } else {
                        uint32_t tmp_c[8];
                        _mm256_storeu_si256((__m256i *)tmp_c, ci);
                        for (int t = 0; t < 8; t++) {
                            rf_m1_update_code(tmp_c[t], 0, drop_singletons, 0, &st, &fault);
                        }
                    }
                } else {
                    for (int t = 0; t < 8; t++) {
                        rf_m1_scalar_val(bf[0][k + t], fb0, 0, drop_singletons, 0, &fu0[c + k + t], &st, &fault);
                    }
                }
            }
            for (; k < nb; k++) {
                rf_m1_scalar_val(bf[0][k], fb0, 0, drop_singletons, 0, &fu0[c + k], &st, &fault);
            }
        }
        for (int j = 0; j < 2; j++) {
            rf_m2_state *const m2 = &m2s[j];
            const __m512d vfb = _mm512_set1_pd(m2->fb);
            const __m512d vcap = _mm512_set1_pd(m2->capd);
            uint32_t *const fu = m2->fu;
            uint32_t *const dcnt = m2->dcnt;
            const uint64_t fbit = 2ULL << j;
            __m256i vmin = (j == 0) ? vmin1 : vmin2;
            __m256i vmax = (j == 0) ? vmax1 : vmax2;
            int k = 0;
            for (; k + 8 <= nb; k += 8) {
                __m512d v = _mm512_load_pd(&bf[1 + j][k]);
                __m512d d = _mm512_sub_pd(v, vfb);
                __mmask8 ok = _mm512_cmp_pd_mask(d, vzero, _CMP_GE_OQ) & _mm512_cmp_pd_mask(d, vcap, _CMP_LT_OQ);
                __m256i ci = _mm512_cvttpd_epi32(d);
                ok &= _mm512_cmp_pd_mask(d, _mm512_cvtepi32_pd(ci), _CMP_EQ_OQ);
                if (RF_LIKELY(ok == 0xFF)) {
                    _mm256_storeu_si256((__m256i *)(fu + c + k), ci);
                    vmin = _mm256_min_epu32(vmin, ci);
                    vmax = _mm256_max_epu32(vmax, ci);
                    uint32_t ti[8];
                    _mm256_storeu_si256((__m256i *)ti, ci);
                    dcnt[ti[0]]++; dcnt[ti[1]]++; dcnt[ti[2]]++; dcnt[ti[3]]++;
                    dcnt[ti[4]]++; dcnt[ti[5]]++; dcnt[ti[6]]++; dcnt[ti[7]]++;
                } else {
                    uint32_t tmp_mn[4];
                    _mm_storeu_si128((__m128i *)tmp_mn, _mm_min_epu32(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1)));
                    uint32_t dmn = tmp_mn[0];
                    if (tmp_mn[1] < dmn) dmn = tmp_mn[1];
                    if (tmp_mn[2] < dmn) dmn = tmp_mn[2];
                    if (tmp_mn[3] < dmn) dmn = tmp_mn[3];
                    _mm_storeu_si128((__m128i *)tmp_mn, _mm_max_epu32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1)));
                    uint32_t dmx = tmp_mn[0];
                    if (tmp_mn[1] > dmx) dmx = tmp_mn[1];
                    if (tmp_mn[2] > dmx) dmx = tmp_mn[2];
                    if (tmp_mn[3] > dmx) dmx = tmp_mn[3];
                    m2->dmin = dmn; m2->dmax = dmx;
                    for (int t = 0; t < 8; t++) {
                        rf_m2_scalar_val(bf[1 + j][k + t], 0, 0, fbit, &fu[c + k + t], m2, &fault);
                    }
                    vmin = _mm256_set1_epi32((int)m2->dmin);
                    vmax = _mm256_set1_epi32((int)m2->dmax);
                }
            }
            if (k < nb) {
                uint32_t tmp_mn[4];
                _mm_storeu_si128((__m128i *)tmp_mn, _mm_min_epu32(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1)));
                uint32_t dmn = tmp_mn[0];
                if (tmp_mn[1] < dmn) dmn = tmp_mn[1];
                if (tmp_mn[2] < dmn) dmn = tmp_mn[2];
                if (tmp_mn[3] < dmn) dmn = tmp_mn[3];
                _mm_storeu_si128((__m128i *)tmp_mn, _mm_max_epu32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1)));
                uint32_t dmx = tmp_mn[0];
                if (tmp_mn[1] > dmx) dmx = tmp_mn[1];
                if (tmp_mn[2] > dmx) dmx = tmp_mn[2];
                if (tmp_mn[3] > dmx) dmx = tmp_mn[3];
                m2->dmin = dmn; m2->dmax = dmx;
                for (; k < nb; k++) {
                    rf_m2_scalar_val(bf[1 + j][k], 0, 0, fbit, &fu[c + k], m2, &fault);
                }
                vmin = _mm256_set1_epi32((int)m2->dmin);
                vmax = _mm256_set1_epi32((int)m2->dmax);
            }
            if (j == 0) { vmin1 = vmin; vmax1 = vmax; }
            else { vmin2 = vmin; vmax2 = vmax; }
        }
        c += nb;
        o_base += nb;
    }
    for (int j = 0; j < 2; j++) {
        __m256i vmn = (j == 0) ? vmin1 : vmin2;
        __m256i vmx = (j == 0) ? vmax1 : vmax2;
        uint32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, _mm_min_epu32(_mm256_castsi256_si128(vmn), _mm256_extracti128_si256(vmn, 1)));
        uint32_t dmn = tmp[0];
        if (tmp[1] < dmn) dmn = tmp[1];
        if (tmp[2] < dmn) dmn = tmp[2];
        if (tmp[3] < dmn) dmn = tmp[3];
        _mm_storeu_si128((__m128i *)tmp, _mm_max_epu32(_mm256_castsi256_si128(vmx), _mm256_extracti128_si256(vmx, 1)));
        uint32_t dmx = tmp[0];
        if (tmp[1] > dmx) dmx = tmp[1];
        if (tmp[2] > dmx) dmx = tmp[2];
        if (tmp[3] > dmx) dmx = tmp[3];
        m2s[j].dmin = dmn;
        m2s[j].dmax = dmx;
    }
    *st0 = st;
    *miss_out = miss;
    *fault_out = fault;
    return c;
}

static RF_NOINLINE __attribute__((target("avx2"))) int rf_fused_leaf_3_1e_2_ols_avx2(
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons,
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0,
    rf_m2_state *m2s, int ev0, double *ep0, const int *bv_in, double *block,
    long long *miss_out, uint64_t *fault_out
) {
    const int b0 = bv_in[0], b1 = bv_in[1];
    const int fv1 = m2s[0].var, fv2 = m2s[1].var;
    const int bv[2] = { b0, b1 };
    RF_ALIGN32 double bf[4][64];
    RF_ALIGN32 double be0[64];
    const __m256d vmv = _mm256_set1_pd(mv);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vfb0 = _mm256_set1_pd(fb0);
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0);
    __m128i vmin1 = _mm_set1_epi32((int)m2s[0].dmin), vmax1 = _mm_set1_epi32((int)m2s[0].dmax);
    __m128i vmin2 = _mm_set1_epi32((int)m2s[1].dmin), vmax2 = _mm_set1_epi32((int)m2s[1].dmax);
    rf_m1_state st = *st0;
    long long miss = *miss_out;
    uint64_t fault = *fault_out;
    int any_neg = 0;
    int c = 0;
    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        double *row_base = block + (size_t)c * 2ULL;
        ST_retcode err_rc = 0;
        {
            double *rp = row_base;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(ev0, o, &be0[k]);
                err_rc |= vdata(fv0, o, &bf[0][k]);
                err_rc |= vdata(fv1, o, &bf[1][k]);
                err_rc |= vdata(fv2, o, &bf[2][k]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            *miss_out = miss; *fault_out = fault; *st0 = st;
            return rf_find_vdata_error_e1(vdata, o_base, nb, fv0, m2s, ev0, bv);
        }
        int any_miss = 0;
        {
            __m256d macc = _mm256_setzero_pd();
            int k = 0;
            for (; k + 4 <= nb; k += 4) {
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_load_pd(&bf[0][k]), vmv, _CMP_GE_OQ));
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_load_pd(&bf[1][k]), vmv, _CMP_GE_OQ));
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_load_pd(&bf[2][k]), vmv, _CMP_GE_OQ));
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_load_pd(&be0[k]), vmv, _CMP_GE_OQ));
            }
            for (; k < nb; k++) {
                any_miss |= (bf[0][k] >= mv) | (bf[1][k] >= mv) | (bf[2][k] >= mv) | (be0[k] >= mv);
            }
            int tot_dbl = nb * 2;
            int i = 0;
            for (; i + 4 <= tot_dbl; i += 4) {
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_loadu_pd(row_base + i), vmv, _CMP_GE_OQ));
            }
            for (; i < tot_dbl; i++) any_miss |= (row_base[i] >= mv);
            any_miss |= (_mm256_movemask_pd(macc) != 0);
        }
        if (RF_UNLIKELY(any_miss)) {
            rf_process_miss_batch(3, 2, 0, mv, drop_singletons, bf, row_base, fb0, fu0, &st, m2s, nb, c, NULL, &miss, &fault, &any_neg);
            for (int k = 0; k < nb; k++) {
                double evv = be0[k];
                if (RF_UNLIKELY(evv >= mv)) {
                    ep0[c + k] = NAN;
                    miss++;
                } else {
                    ep0[c + k] = evv;
                }
            }
            vmin1 = _mm_min_epu32(vmin1, _mm_set1_epi32((int)m2s[0].dmin));
            vmax1 = _mm_max_epu32(vmax1, _mm_set1_epi32((int)m2s[0].dmax));
            vmin2 = _mm_min_epu32(vmin2, _mm_set1_epi32((int)m2s[1].dmin));
            vmax2 = _mm_max_epu32(vmax2, _mm_set1_epi32((int)m2s[1].dmax));
            c += nb;
            o_base += nb;
            continue;
        }
        memcpy(ep0 + c, be0, (size_t)nb * sizeof(double));
        {
            int k = 0;
            for (; k + 4 <= nb; k += 4) {
                __m256d v = _mm256_load_pd(&bf[0][k]);
                __m256d d = _mm256_sub_pd(v, vfb0);
                __m256d ok = _mm256_and_pd(_mm256_cmp_pd(d, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d, vmax_i32, _CMP_LT_OQ));
                __m128i ci = _mm256_cvttpd_epi32(d);
                ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, _mm256_cvtepi32_pd(ci), _CMP_EQ_OQ));
                if (RF_LIKELY(_mm256_movemask_pd(ok) == 0xF)) {
                    _mm_storeu_si128((__m128i *)(fu0 + c + k), ci);
                    if (RF_LIKELY(st.hc && st.cc <= 2147483647ULL && _mm_movemask_epi8(_mm_cmpeq_epi32(ci, _mm_set1_epi32((int)st.cc))) == 0xFFFF)) {
                        st.cn += 4ULL;
                    } else {
                        uint32_t c0 = (uint32_t)_mm_cvtsi128_si32(ci);
                        uint32_t c1 = (uint32_t)_mm_extract_epi32(ci, 1);
                        uint32_t c2 = (uint32_t)_mm_extract_epi32(ci, 2);
                        uint32_t c3 = (uint32_t)_mm_extract_epi32(ci, 3);
                        rf_m1_update_code(c0, 0, drop_singletons, 0, &st, &fault);
                        rf_m1_update_code(c1, 0, drop_singletons, 0, &st, &fault);
                        rf_m1_update_code(c2, 0, drop_singletons, 0, &st, &fault);
                        rf_m1_update_code(c3, 0, drop_singletons, 0, &st, &fault);
                    }
                } else {
                    for (int t = 0; t < 4; t++) {
                        rf_m1_scalar_val(bf[0][k + t], fb0, 0, drop_singletons, 0, &fu0[c + k + t], &st, &fault);
                    }
                }
            }
            for (; k < nb; k++) {
                rf_m1_scalar_val(bf[0][k], fb0, 0, drop_singletons, 0, &fu0[c + k], &st, &fault);
            }
        }
        for (int j = 0; j < 2; j++) {
            rf_m2_state *const m2 = &m2s[j];
            const __m256d vfb = _mm256_set1_pd(m2->fb);
            const __m256d vcap = _mm256_set1_pd(m2->capd);
            uint32_t *const fu = m2->fu;
            uint32_t *const dcnt = m2->dcnt;
            const uint64_t fbit = 2ULL << j;
            __m128i vmin = (j == 0) ? vmin1 : vmin2;
            __m128i vmax = (j == 0) ? vmax1 : vmax2;
            int k = 0;
            for (; k + 4 <= nb; k += 4) {
                __m256d v = _mm256_load_pd(&bf[1 + j][k]);
                __m256d d = _mm256_sub_pd(v, vfb);
                __m256d ok = _mm256_and_pd(_mm256_cmp_pd(d, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d, vcap, _CMP_LT_OQ));
                __m128i ci = _mm256_cvttpd_epi32(d);
                ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, _mm256_cvtepi32_pd(ci), _CMP_EQ_OQ));
                if (RF_LIKELY(_mm256_movemask_pd(ok) == 0xF)) {
                    _mm_storeu_si128((__m128i *)(fu + c + k), ci);
                    vmin = _mm_min_epu32(vmin, ci);
                    vmax = _mm_max_epu32(vmax, ci);
                    uint32_t i0 = (uint32_t)_mm_cvtsi128_si32(ci);
                    uint32_t i1 = (uint32_t)_mm_extract_epi32(ci, 1);
                    uint32_t i2 = (uint32_t)_mm_extract_epi32(ci, 2);
                    uint32_t i3 = (uint32_t)_mm_extract_epi32(ci, 3);
                    dcnt[i0]++; dcnt[i1]++; dcnt[i2]++; dcnt[i3]++;
                } else {
                    uint32_t tmp_mn[4];
                    _mm_storeu_si128((__m128i *)tmp_mn, vmin);
                    uint32_t dmn = tmp_mn[0];
                    if (tmp_mn[1] < dmn) dmn = tmp_mn[1];
                    if (tmp_mn[2] < dmn) dmn = tmp_mn[2];
                    if (tmp_mn[3] < dmn) dmn = tmp_mn[3];
                    _mm_storeu_si128((__m128i *)tmp_mn, vmax);
                    uint32_t dmx = tmp_mn[0];
                    if (tmp_mn[1] > dmx) dmx = tmp_mn[1];
                    if (tmp_mn[2] > dmx) dmx = tmp_mn[2];
                    if (tmp_mn[3] > dmx) dmx = tmp_mn[3];
                    m2->dmin = dmn; m2->dmax = dmx;
                    for (int t = 0; t < 4; t++) {
                        rf_m2_scalar_val(bf[1 + j][k + t], 0, 0, fbit, &fu[c + k + t], m2, &fault);
                    }
                    vmin = _mm_set1_epi32((int)m2->dmin);
                    vmax = _mm_set1_epi32((int)m2->dmax);
                }
            }
            if (k < nb) {
                uint32_t tmp_mn[4];
                _mm_storeu_si128((__m128i *)tmp_mn, vmin);
                uint32_t dmn = tmp_mn[0];
                if (tmp_mn[1] < dmn) dmn = tmp_mn[1];
                if (tmp_mn[2] < dmn) dmn = tmp_mn[2];
                if (tmp_mn[3] < dmn) dmn = tmp_mn[3];
                _mm_storeu_si128((__m128i *)tmp_mn, vmax);
                uint32_t dmx = tmp_mn[0];
                if (tmp_mn[1] > dmx) dmx = tmp_mn[1];
                if (tmp_mn[2] > dmx) dmx = tmp_mn[2];
                if (tmp_mn[3] > dmx) dmx = tmp_mn[3];
                m2->dmin = dmn; m2->dmax = dmx;
                for (; k < nb; k++) {
                    rf_m2_scalar_val(bf[1 + j][k], 0, 0, fbit, &fu[c + k], m2, &fault);
                }
                vmin = _mm_set1_epi32((int)m2->dmin);
                vmax = _mm_set1_epi32((int)m2->dmax);
            }
            if (j == 0) { vmin1 = vmin; vmax1 = vmax; }
            else { vmin2 = vmin; vmax2 = vmax; }
        }
        c += nb;
        o_base += nb;
    }
    for (int j = 0; j < 2; j++) {
        uint32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, (j == 0) ? vmin1 : vmin2);
        uint32_t dmn = tmp[0];
        if (tmp[1] < dmn) dmn = tmp[1];
        if (tmp[2] < dmn) dmn = tmp[2];
        if (tmp[3] < dmn) dmn = tmp[3];
        _mm_storeu_si128((__m128i *)tmp, (j == 0) ? vmax1 : vmax2);
        uint32_t dmx = tmp[0];
        if (tmp[1] > dmx) dmx = tmp[1];
        if (tmp[2] > dmx) dmx = tmp[2];
        if (tmp[3] > dmx) dmx = tmp[3];
        m2s[j].dmin = dmn;
        m2s[j].dmax = dmx;
    }
    *st0 = st;
    *miss_out = miss;
    *fault_out = fault;
    return c;
}
#endif

static RF_NOINLINE int rf_fused_leaf_3_1e_2_ols_scalar(
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons,
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0,
    rf_m2_state *m2s, int ev0, double *ep0, const int *bv_in, double *block,
    long long *miss_out, uint64_t *fault_out
) {
    const int b0 = bv_in[0], b1 = bv_in[1];
    const int fv1 = m2s[0].var, fv2 = m2s[1].var;
    const int bv[2] = { b0, b1 };
    RF_ALIGN32 double bf[4][64];
    RF_ALIGN32 double be0[64];
    rf_m1_state st = *st0;
    long long miss = *miss_out;
    uint64_t fault = *fault_out;
    int any_neg = 0;
    int c = 0;
    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        double *row_base = block + (size_t)c * 2ULL;
        ST_retcode err_rc = 0;
        {
            double *rp = row_base;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(ev0, o, &be0[k]);
                err_rc |= vdata(fv0, o, &bf[0][k]);
                err_rc |= vdata(fv1, o, &bf[1][k]);
                err_rc |= vdata(fv2, o, &bf[2][k]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            *miss_out = miss; *fault_out = fault; *st0 = st;
            return rf_find_vdata_error_e1(vdata, o_base, nb, fv0, m2s, ev0, bv);
        }
        int any_miss = 0;
        for (int k = 0; k < nb; k++) {
            any_miss |= (bf[0][k] >= mv) | (bf[1][k] >= mv) | (bf[2][k] >= mv) | (be0[k] >= mv);
        }
        for (int i = 0; i < nb * 2; i++) any_miss |= (row_base[i] >= mv);
        if (RF_UNLIKELY(any_miss)) {
            rf_process_miss_batch(3, 2, 0, mv, drop_singletons, bf, row_base, fb0, fu0, &st, m2s, nb, c, NULL, &miss, &fault, &any_neg);
            for (int k = 0; k < nb; k++) {
                double evv = be0[k];
                if (RF_UNLIKELY(evv >= mv)) {
                    ep0[c + k] = NAN;
                    miss++;
                } else {
                    ep0[c + k] = evv;
                }
            }
            c += nb;
            o_base += nb;
            continue;
        }
        memcpy(ep0 + c, be0, (size_t)nb * sizeof(double));
        for (int k = 0; k < nb; k++) {
            rf_m1_scalar_val(bf[0][k], fb0, 0, drop_singletons, 0, &fu0[c + k], &st, &fault);
        }
        for (int j = 0; j < 2; j++) {
            rf_m2_state *const m2 = &m2s[j];
            const uint64_t fbit = 2ULL << j;
            for (int k = 0; k < nb; k++) {
                rf_m2_scalar_val(bf[1 + j][k], 0, 0, fbit, &m2->fu[c + k], m2, &fault);
            }
        }
        c += nb;
        o_base += nb;
    }
    *st0 = st;
    *miss_out = miss;
    *fault_out = fault;
    return c;
}

static int rf_fused_leaf_3_1e_2_ols(
    ST_IIIDp vdata, ST_double mv, int o1, int o2, int drop_singletons,
    int fv0, double fb0, uint32_t *fu0, rf_m1_state *st0,
    rf_m2_state *m2s, int ev0, double *ep0, const int *bv_in, double *block,
    long long *miss_out, uint64_t *fault_out
) {
#if RF_HAVE_X86_AVX2
    if (rf_has_avx512()) {
        return rf_fused_leaf_3_1e_2_ols_avx512(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, ev0, ep0, bv_in, block, miss_out, fault_out);
    }
    if (rf_has_avx2()) {
        return rf_fused_leaf_3_1e_2_ols_avx2(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, ev0, ep0, bv_in, block, miss_out, fault_out);
    }
#endif
    return rf_fused_leaf_3_1e_2_ols_scalar(vdata, mv, o1, o2, drop_singletons, fv0, fb0, fu0, st0, m2s, ev0, ep0, bv_in, block, miss_out, fault_out);
}

/* Fused sample scan for cmd=prepare: reads factors (0=f64, 1=sorted u32, 2=direct table [0..fac_caps[j])),
   extra variables (slopes + weights), and block_vars (model variables, depvar in [0]) in o1..=o2.
   Maintains per-chunk sorted run stats (8 u64s/factor: first_code, first_cnt, first_pos, last_code,
   last_cnt, last_pos, any_interior_drop, non_dense) and direct-table (dt_cnt, dt_pos, dt_minmax),
   plus optional y_flags_out (0/1/2) and any_neg_y detection.
   Sets fault_mask |= (1ULL << j) when factor j violates its probed mode bounds or sorting. */
RF_HIDDEN int rf_read_sample_fused(
    int tv,
    const int *fac_vars,
    int nfac,
    const int *fac_modes,
    const double *fac_bases,
    const uint32_t *fac_caps,
    uint32_t *const *fac_u32_out,
    double *const *fac_f64_out,
    const int *extra_vars,
    int nextra,
    double *const *extra_cols,
    const int *block_vars,
    int nblock,
    double *block,
    int o1,
    int o2,
    int cap,
    int *obs_out,
    int write_y_flags,
    int sep_mode,
    int drop_singletons,
    uint8_t *y_flags_out,
    uint32_t *const *dt_cnt,
    uint32_t *const *dt_pos,
    uint32_t *dt_minmax,
    uint64_t *sorted_stats,
    long long *nmiss_out,
    uint64_t *fault_mask_out,
    int *any_neg_y_out,
    double *sums4_out
) {
    if (nfac <= 0 || nfac > 16 || nextra < 0 || nextra > 16 || nblock < 0 || nblock > 32) return -198;
    if (sums4_out) {
        sums4_out[0] = NAN;
        sums4_out[1] = 0.0;
        sums4_out[2] = 0.0;
        sums4_out[3] = 0.0;
    }
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    long long miss = 0;
    uint64_t fault = 0;
    int any_neg = 0;
    int c = 0;

    int fv[16], fm[16];
    double fb[16];
    uint32_t dcap[16];
    uint32_t *fu32[16];
    double *ff64[16];
    uint32_t *dcnt[16], *dpos[16];
    uint32_t dmin[16], dmax[16];

    uint64_t fcode[16], fcnt[16], fpos[16];
    uint64_t ccode[16], ccnt[16], cpos[16];
    uint8_t has_cur[16], fdone[16], idrop[16], ndense[16];

    for (int j = 0; j < nfac; j++) {
        fv[j] = fac_vars[j];
        fm[j] = fac_modes[j];
        fb[j] = fac_bases[j];
        dcap[j] = fac_caps[j];
        fu32[j] = fac_u32_out[j];
        ff64[j] = fac_f64_out[j];
        dcnt[j] = dt_cnt[j];
        dpos[j] = dt_pos ? dt_pos[j] : NULL;
        dmin[j] = (fm[j] == 2) ? dcap[j] : 65536u;
        dmax[j] = 0u;
        fcode[j] = fcnt[j] = fpos[j] = 0;
        ccode[j] = ccnt[j] = cpos[j] = 0;
        has_cur[j] = fdone[j] = idrop[j] = ndense[j] = 0;
        for (int s = 0; s < 8; s++) sorted_stats[j * 8 + s] = 0;
    }

    int ev[16];
    double *ep[16];
    for (int j = 0; j < nextra; j++) {
        ev[j] = extra_vars[j];
        ep[j] = extra_cols[j];
    }
    int bv[32];
    for (int j = 0; j < nblock; j++) bv[j] = block_vars[j];

    const int check_y = (write_y_flags || sep_mode > 0) && nblock > 0;
    const int need_pos_stats = (sep_mode > 0) && nblock > 0;

#define RF_FUSED_READ_DBL(var, dst) do { \
    ST_retcode _rc = vdata((var), o, &(dst)); \
    if (RF_UNLIKELY(_rc != 0)) return -(int)_rc; \
    if (RF_UNLIKELY((dst) >= mv)) { \
        (dst) = NAN; \
        miss++; \
    } \
} while (0)

#define RF_FUSED_FAC_STEP(j, ynz) do { \
    ST_double _v; \
    ST_retcode _rc = vdata(fv[(j)], o, &_v); \
    if (RF_UNLIKELY(_rc != 0)) return -(int)_rc; \
    if (RF_UNLIKELY(_v >= mv)) { \
        _v = NAN; \
        miss++; \
        if (fm[(j)] == 0) ff64[(j)][c] = NAN; \
        else fault |= (1ULL << (j)); \
    } else if (fm[(j)] == 0) { \
        ff64[(j)][c] = _v; \
    } else if (fm[(j)] == 1) { \
        double _d = _v - fb[(j)]; \
        if (RF_UNLIKELY(!(_d >= 0.0 && _d < 4294967294.0))) { \
            fault |= (1ULL << (j)); \
        } else { \
            uint32_t _code = (uint32_t)_d; \
            if (RF_UNLIKELY((double)_code != _d)) { \
                fault |= (1ULL << (j)); \
            } else { \
                fu32[(j)][c] = _code; \
                if (!has_cur[(j)]) { \
                    has_cur[(j)] = 1; \
                    fcode[(j)] = _code; \
                    ccode[(j)] = _code; \
                    ccnt[(j)] = 1; \
                    cpos[(j)] = (uint64_t)(ynz); \
                } else if ((uint64_t)_code < ccode[(j)]) { \
                    fault |= (1ULL << (j)); \
                } else if ((uint64_t)_code == ccode[(j)]) { \
                    ccnt[(j)]++; \
                    cpos[(j)] += (uint64_t)(ynz); \
                } else { \
                    if ((uint64_t)_code > ccode[(j)] + 1ULL) ndense[(j)] = 1; \
                    if (!fdone[(j)]) { \
                        fcnt[(j)] = ccnt[(j)]; \
                        fpos[(j)] = cpos[(j)]; \
                        fdone[(j)] = 1; \
                    } else { \
                        uint64_t _rn = ccnt[(j)], _rp = cpos[(j)]; \
                        if ((drop_singletons && _rn == 1ULL) || \
                            (sep_mode == 1 && _rp == 0ULL) || \
                            (sep_mode == 2 && (_rp == 0ULL || _rp == _rn))) { \
                            idrop[(j)] = 1; \
                        } \
                    } \
                    ccode[(j)] = _code; \
                    ccnt[(j)] = 1; \
                    cpos[(j)] = (uint64_t)(ynz); \
                } \
            } \
        } \
    } else { \
        double _d = _v - fb[(j)]; \
        double _cap = (double)dcap[(j)]; \
        if (RF_UNLIKELY(!(_d >= 0.0 && _d < _cap))) { \
            fault |= (1ULL << (j)); \
        } else { \
            uint32_t _idx = (uint32_t)_d; \
            if (RF_UNLIKELY((double)_idx != _d)) { \
                fault |= (1ULL << (j)); \
            } else { \
                fu32[(j)][c] = _idx; \
                dcnt[(j)][_idx]++; \
                if (_idx < dmin[(j)]) dmin[(j)] = _idx; \
                if (_idx > dmax[(j)]) dmax[(j)] = _idx; \
                if (need_pos_stats && (ynz)) dpos[(j)][_idx]++; \
            } \
        } \
    } \
} while (0)

    if (tv == 0) {
        long long n = (o2 >= o1) ? ((long long)o2 - (long long)o1 + 1) : 0;
        if (n > cap) return -9999;
#define RF_CALL_LEAF(FN, NF_VAL, SEP_VAL) do { \
    rf_m1_state _st0; \
    memset(&_st0, 0, sizeof(_st0)); \
    rf_m2_state _m2s[3]; \
    memset(_m2s, 0, sizeof(_m2s)); \
    for (int _k = 0; _k < (NF_VAL) - 1; _k++) { \
        int _f = _k + 1; \
        _m2s[_k].var = fv[_f]; \
        _m2s[_k].fb = fb[_f]; \
        _m2s[_k].capd = (double)dcap[_f]; \
        _m2s[_k].cap = dcap[_f]; \
        _m2s[_k].fu = fu32[_f]; \
        _m2s[_k].dcnt = dcnt[_f]; \
        _m2s[_k].dpos = (SEP_VAL) ? dpos[_f] : NULL; \
        _m2s[_k].dmin = dcap[_f]; \
        _m2s[_k].dmax = 0u; \
    } \
    int _ret = (FN)(vdata, mv, o1, o2, drop_singletons, fv[0], fb[0], fu32[0], &_st0, _m2s, bv, block, y_flags_out, &miss, &fault, &any_neg, ((SEP_VAL) && nblock == 2) ? sums4_out : NULL); \
    if (RF_UNLIKELY(_ret < 0)) return _ret; \
    c = _ret; \
    has_cur[0] = (uint8_t)_st0.hc; fdone[0] = (uint8_t)_st0.fdn; idrop[0] = (uint8_t)_st0.idr; ndense[0] = (uint8_t)_st0.ndn; \
    fcode[0] = _st0.fc; fcnt[0] = _st0.fn; fpos[0] = _st0.fp; ccode[0] = _st0.cc; ccnt[0] = _st0.cn; cpos[0] = _st0.cp; \
    for (int _k = 0; _k < (NF_VAL) - 1; _k++) { \
        dmin[_k + 1] = _m2s[_k].dmin; \
        dmax[_k + 1] = _m2s[_k].dmax; \
    } \
} while (0)
        if (!check_y && !obs_out && nextra == 0 && nfac == 2 && fm[0] == 1 && fm[1] == 2 && nblock == 2) {
            RF_CALL_LEAF(rf_fused_leaf_2_2_ols, 2, 0);
        } else if (!check_y && !obs_out && nextra == 0 && nfac == 3 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && nblock == 2) {
            RF_CALL_LEAF(rf_fused_leaf_3_2_ols, 3, 0);
        } else if (!check_y && !obs_out && nextra == 0 && nfac == 3 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && nblock == 6) {
            RF_CALL_LEAF(rf_fused_leaf_3_6_ols, 3, 0);
        } else if (!check_y && !obs_out && nextra == 0 && nfac == 3 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && nblock == 11) {
            RF_CALL_LEAF(rf_fused_leaf_3_11_ols, 3, 0);
        } else if (!check_y && !obs_out && nextra == 0 && nfac == 4 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && fm[3] == 2 && nblock == 2) {
            RF_CALL_LEAF(rf_fused_leaf_4_2_ols, 4, 0);
        } else if (write_y_flags && sep_mode == 1 && !obs_out && nextra == 0 && nfac == 3 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && nblock == 2) {
            RF_CALL_LEAF(rf_fused_leaf_3_2_sep, 3, 1);
        } else if (write_y_flags && sep_mode == 1 && !obs_out && nextra == 0 && nfac == 3 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && nblock == 6) {
            RF_CALL_LEAF(rf_fused_leaf_3_6_sep, 3, 1);
        } else if (!check_y && !obs_out && nextra == 1 && nfac == 3 && fm[0] == 1 && fm[1] == 2 && fm[2] == 2 && nblock == 2) {
            rf_m1_state _st0;
            memset(&_st0, 0, sizeof(_st0));
            rf_m2_state _m2s[2];
            memset(_m2s, 0, sizeof(_m2s));
            for (int _k = 0; _k < 2; _k++) {
                int _f = _k + 1;
                _m2s[_k].var = fv[_f];
                _m2s[_k].fb = fb[_f];
                _m2s[_k].capd = (double)dcap[_f];
                _m2s[_k].cap = dcap[_f];
                _m2s[_k].fu = fu32[_f];
                _m2s[_k].dcnt = dcnt[_f];
                _m2s[_k].dpos = NULL;
                _m2s[_k].dmin = dcap[_f];
                _m2s[_k].dmax = 0u;
            }
            int _ret = rf_fused_leaf_3_1e_2_ols(vdata, mv, o1, o2, drop_singletons, fv[0], fb[0], fu32[0], &_st0, _m2s, ev[0], ep[0], bv, block, &miss, &fault);
            if (RF_UNLIKELY(_ret < 0)) return _ret;
            c = _ret;
            has_cur[0] = (uint8_t)_st0.hc; fdone[0] = (uint8_t)_st0.fdn; idrop[0] = (uint8_t)_st0.idr; ndense[0] = (uint8_t)_st0.ndn;
            fcode[0] = _st0.fc; fcnt[0] = _st0.fn; fpos[0] = _st0.fp; ccode[0] = _st0.cc; ccnt[0] = _st0.cn; cpos[0] = _st0.cp;
            for (int _k = 0; _k < 2; _k++) {
                dmin[_k + 1] = _m2s[_k].dmin;
                dmax[_k + 1] = _m2s[_k].dmax;
            }
        } else {
            double *row = nblock > 0 ? block : NULL;
            for (int o = o1; o <= o2; o++) {
                if (obs_out) obs_out[c] = o;
                int ynz = 0;
                if (nblock > 0) {
                    for (int j = 0; j < nblock; j++) RF_FUSED_READ_DBL(bv[j], row[j]);
                    if (check_y) {
                        double yv = row[0];
                        if (RF_UNLIKELY(yv < 0.0)) any_neg = 1;
                        ynz = (yv != 0.0);
                        if (write_y_flags) y_flags_out[c] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2);
                    }
                    row += nblock;
                }
                for (int j = 0; j < nextra; j++) RF_FUSED_READ_DBL(ev[j], ep[j][c]);
                for (int j = 0; j < nfac; j++) RF_FUSED_FAC_STEP(j, ynz);
                c++;
            }
        }
#undef RF_CALL_LEAF
    } else {
        double *row = nblock > 0 ? block : NULL;
        for (int o = o1; o <= o2; o++) {
            ST_double t;
            ST_retcode rc = vdata(tv, o, &t);
            if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            if (t == 0) continue;
            if (RF_UNLIKELY(c == cap)) return -9999;
            if (obs_out) obs_out[c] = o;
            int ynz = 0;
            if (nblock > 0) {
                for (int j = 0; j < nblock; j++) RF_FUSED_READ_DBL(bv[j], row[j]);
                if (check_y) {
                    double yv = row[0];
                    if (RF_UNLIKELY(yv < 0.0)) any_neg = 1;
                    ynz = (yv != 0.0);
                    if (write_y_flags) y_flags_out[c] = (yv == 0.0) ? 0 : ((yv > 0.0) ? 1 : 2);
                }
                row += nblock;
            }
            for (int j = 0; j < nextra; j++) RF_FUSED_READ_DBL(ev[j], ep[j][c]);
            for (int j = 0; j < nfac; j++) RF_FUSED_FAC_STEP(j, ynz);
            c++;
        }
    }

#undef RF_FUSED_READ_DBL
#undef RF_FUSED_FAC_STEP

    for (int j = 0; j < nfac; j++) {
        dt_minmax[2 * j] = dmin[j];
        dt_minmax[2 * j + 1] = dmax[j];
        if (fm[j] == 1 && has_cur[j]) {
            if (!fdone[j]) {
                fcnt[j] = ccnt[j];
                fpos[j] = cpos[j];
            }
            sorted_stats[j * 8 + 0] = fcode[j];
            sorted_stats[j * 8 + 1] = fcnt[j];
            sorted_stats[j * 8 + 2] = fpos[j];
            sorted_stats[j * 8 + 3] = ccode[j];
            sorted_stats[j * 8 + 4] = ccnt[j];
            sorted_stats[j * 8 + 5] = cpos[j];
            sorted_stats[j * 8 + 6] = idrop[j];
            sorted_stats[j * 8 + 7] = ndense[j];
        }
    }

    *nmiss_out = miss;
    *fault_mask_out = fault;
    *any_neg_y_out = any_neg;
    return c;
}

/* Finds nc + 1 observation boundaries [bounds_out[0]..bounds_out[nc]] aligned to segment transitions
   of sorted variable fv0 (bounded by max_advance steps per cut). Returns 1 on success, 0 on missing /
   unsorted / advance cap (caller falls back), or -rc on Stata SPI error. */
RF_HIDDEN int rf_align_fe0_chunks(int fv0, int o1, int o2, int nc, int max_advance, int *bounds_out) {
    if (nc <= 0 || max_advance < 0 || o2 < o1) return 0;
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    long long total = (long long)o2 - (long long)o1 + 1LL;
    bounds_out[0] = o1;
    bounds_out[nc] = o2 + 1;
    for (int i = 1; i < nc; i++) {
        int b = o1 + (int)(((long long)i * total) / (long long)nc);
        if (b < bounds_out[i - 1]) b = bounds_out[i - 1];
        if (b > o2) {
            bounds_out[i] = o2 + 1;
            continue;
        }
        if (b == bounds_out[i - 1]) {
            bounds_out[i] = b;
            continue;
        }
        ST_double prev;
        ST_retcode rc = vdata(fv0, b - 1, &prev);
        if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        if (RF_UNLIKELY(prev >= mv || isnan(prev))) return 0;
        int adv = 0;
        while (b <= o2 && adv < max_advance) {
            ST_double cur;
            rc = vdata(fv0, b, &cur);
            if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            if (RF_UNLIKELY(cur >= mv || isnan(cur) || cur < prev)) return 0;
            if (cur > prev) break;
            b++;
            adv++;
        }
        if (b <= o2 && adv == max_advance) return 0;
        bounds_out[i] = b;
    }
    return 1;
}

/* Reads vars[0..nv] at a single observation obs. Returns 1 on success, 0 if missing, -rc on SPI error. */
RF_HIDDEN int rf_read_row_at(const int *vars, int nv, int obs, double *out) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    for (int j = 0; j < nv; j++) {
        ST_double v;
        ST_retcode rc = vdata(vars[j], obs, &v);
        if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        if (RF_UNLIKELY(v >= mv || isnan(v))) return 0;
        out[j] = v;
    }
    return 1;
}

static inline uint8_t rf_uf_find(uint8_t *uf, uint8_t x) {
    while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    return x;
}

static inline void rf_uf_union(uint8_t *uf, uint8_t a, uint8_t b) {
    uint8_t ra = rf_uf_find(uf, a);
    uint8_t rb = rf_uf_find(uf, b);
    if (ra != rb) {
        if (ra < rb) uf[rb] = ra;
        else uf[ra] = rb;
    }
}

static inline void rf_stream_2fe_flush_ones(
    uint64_t mask,
    double invk_sum,
    uint64_t cnt,
    uint32_t span1,
    double * restrict s_11
) {
    uint8_t idx[64];
    int k = 0;
    uint64_t m = mask;
    while (m) {
        int b = rf_ctz64(m);
        idx[k++] = (uint8_t)b;
        m &= m - 1ULL;
    }
    double d_inc = (double)cnt - invk_sum;
    for (int a = 0; a < k; a++) {
        uint32_t ca = idx[a];
        s_11[(size_t)ca * (size_t)span1 + (size_t)ca] += d_inc;
        for (int b = a + 1; b < k; b++) {
            uint32_t cb = idx[b];
            s_11[(size_t)ca * (size_t)span1 + (size_t)cb] -= invk_sum;
        }
    }
}

static inline void rf_stream_2fe_symmetrize_s11(uint32_t span1, double * restrict s_11) {
    for (uint32_t i = 0; i < span1; i++) {
        for (uint32_t j = i + 1; j < span1; j++) {
            double v = s_11[(size_t)i * (size_t)span1 + (size_t)j] + s_11[(size_t)j * (size_t)span1 + (size_t)i];
            s_11[(size_t)i * (size_t)span1 + (size_t)j] = v;
            s_11[(size_t)j * (size_t)span1 + (size_t)i] = v;
        }
    }
}

static RF_NOINLINE int rf_stream_2fe_finish_seg(
    uint64_t seg_k,
    int drop_singletons,
    int r,
    uint32_t span1,
    const double *seg_sum,
    const double *seg_d,
    int seg_d_stride,
    const uint8_t *seg_c1,
    uint32_t *seg_cnt,
    const uint8_t *touched,
    uint32_t nt,
    uint64_t seg_mask,
    uint64_t *main_comp_mask,
    uint64_t *last_ones_mask,
    uint64_t *last_ones_cnt,
    double *last_ones_invk,
    double *b1_gram,
    double *s_11,
    double *rhs1,
    uint8_t *uf
) {
    if (RF_UNLIKELY(drop_singletons && seg_k == 1ULL)) return -1;
    double inv_k = 1.0 / (double)seg_k;
    for (int a = 0; a < r; a++) {
        double sa = inv_k * seg_sum[a];
        double *bg_row = b1_gram + (size_t)a * (size_t)r;
        for (int b = a; b < r; b++) {
            bg_row[b] += sa * seg_sum[b];
        }
    }
    double seg_mean[12];
    for (int j = 0; j < r; j++) seg_mean[j] = inv_k * seg_sum[j];
    if (seg_k <= 64ULL) {
        int nk = (int)seg_k;
        if (r == 2) {
            double m0 = seg_mean[0], m1 = seg_mean[1];
            for (int p = 0; p < nk; p++) {
                double *rp = rhs1 + (size_t)seg_c1[p] * 2u;
                const double *dp = seg_d + (size_t)p * (size_t)seg_d_stride;
                rp[0] += dp[0] - m0;
                rp[1] += dp[1] - m1;
            }
        } else {
            for (int p = 0; p < nk; p++) {
                double *rp = rhs1 + (size_t)seg_c1[p] * (size_t)r;
                const double *dp = seg_d + (size_t)p * (size_t)seg_d_stride;
                for (int j = 0; j < r; j++) rp[j] += dp[j] - seg_mean[j];
            }
        }
    } else {
        for (uint32_t a = 0; a < nt; a++) {
            uint32_t ca = touched[a];
            double scale = (double)seg_cnt[ca] * inv_k;
            double *rp = rhs1 + (size_t)ca * (size_t)r;
            for (int j = 0; j < r; j++) rp[j] -= scale * seg_sum[j];
        }
    }

    uint64_t mc = *main_comp_mask;
    if (RF_UNLIKELY(mc == 0ULL)) {
        uint8_t root = touched[0];
        for (uint32_t a = 1; a < nt; a++) rf_uf_union(uf, root, touched[a]);
        *main_comp_mask = seg_mask;
    } else if (RF_UNLIKELY((seg_mask & mc) != seg_mask)) {
        uint8_t root = touched[0];
        for (uint32_t a = 1; a < nt; a++) rf_uf_union(uf, root, touched[a]);
        if ((seg_mask & mc) != 0ULL) *main_comp_mask = mc | seg_mask;
    }

    if (RF_LIKELY(seg_k == (uint64_t)nt)) {
        for (uint32_t a = 0; a < nt; a++) seg_cnt[touched[a]] = 0u;
        if (*last_ones_cnt > 0ULL && seg_mask == *last_ones_mask) {
            *last_ones_invk += inv_k;
            (*last_ones_cnt)++;
        } else {
            if (*last_ones_cnt > 0ULL) {
                rf_stream_2fe_flush_ones(*last_ones_mask, *last_ones_invk, *last_ones_cnt, span1, s_11);
            }
            *last_ones_mask = seg_mask;
            *last_ones_invk = inv_k;
            *last_ones_cnt = 1ULL;
        }
    } else {
        for (uint32_t a = 0; a < nt; a++) {
            uint32_t ca = touched[a];
            double wa = (double)seg_cnt[ca];
            s_11[(size_t)ca * (size_t)span1 + (size_t)ca] += wa - wa * wa * inv_k;
            for (uint32_t b = a + 1; b < nt; b++) {
                uint32_t cb = touched[b];
                double wb = (double)seg_cnt[cb];
                s_11[(size_t)ca * (size_t)span1 + (size_t)cb] -= wa * wb * inv_k;
            }
            seg_cnt[ca] = 0u;
        }
    }
    return 0;
}

#if RF_HAVE_X86_AVX2
static RF_NOINLINE ST_retcode rf_gather_2fe_r2(
    ST_IIIDp vdata,
    int o_base,
    int nb,
    int fv0,
    int fv1,
    int b0,
    int b1,
    double * restrict bf0,
    double * restrict bf1,
    double * restrict rp
) {
    ST_retcode err_rc = 0;
    for (int k = 0; k < nb; k++, rp += 2) {
        int o = o_base + k;
        err_rc |= vdata(fv0, o, &bf0[k]);
        err_rc |= vdata(fv1, o, &bf1[k]);
        err_rc |= vdata(b0, o, &rp[0]);
        err_rc |= vdata(b1, o, &rp[1]);
    }
    return err_rc;
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_ols_2fe_small_r2_avx2(
    int o1, int o2,
    int fv0, double fb0,
    int fv1, double fb1, uint32_t span1,
    const int *bv_in, const double *c0_in, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    uint32_t *fe1_cnt, uint8_t *uf,
    double *sum_d, double *sum_d2, double *sum_raw2, double *g_xx, double *b1_gram,
    double *s_11, double *rhs1, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    const int b0 = bv_in[0], b1 = bv_in[1];
    RF_ALIGN32 double bf0[640], bf1[640], bmod[640 * 2];
    RF_ALIGN32 uint32_t codes0[640], codes1[640];
    double seg_sum[2] = { 0.0, 0.0 };
    RF_ALIGN32 double seg_d2[64 * 2];
    uint8_t seg_c1[64];
    uint32_t seg_cnt[64];
    uint8_t touched[64];
    memset(seg_cnt, 0, sizeof(seg_cnt));
    uint32_t nt = 0;
    int have_seg = 0;
    uint64_t seg_fe0 = 0, seg_k = 0, g0 = 0, n_obs = 0, first_fe0 = 0, last_fe0 = 0;
    uint64_t seg_mask = 0ULL, main_comp_mask = 0ULL, last_ones_mask = 0ULL, last_ones_cnt = 0ULL;
    double last_ones_invk = 0.0;

    const __m256d vmv = _mm256_set1_pd(mv);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vfb0 = _mm256_set1_pd(fb0);
    const __m256d vfb1 = _mm256_set1_pd(fb1);
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0);
    const __m256d vcap1 = _mm256_set1_pd((double)span1);
    const __m256i vid07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    const __m128d vc0_128 = _mm_loadu_pd(c0_in);
    const __m256d vc0_2 = _mm256_broadcast_pd(&vc0_128);
    __m256d vsd_2 = _mm256_setzero_pd(), vsd2_2 = _mm256_setzero_pd();
    __m256d vsr_2 = _mm256_setzero_pd(), vg01_2 = _mm256_setzero_pd();

    /* Deferred id10 accumulators for balanced 10-period segments (`codes1 == 0..9`). */
    __m256d vr01 = _mm256_setzero_pd(), vr23 = _mm256_setzero_pd(), vr45 = _mm256_setzero_pd();
    __m256d vr67 = _mm256_setzero_pd(), vr89 = _mm256_setzero_pd();
    __m128d vmean_sub = _mm_setzero_pd();
    uint64_t id10_cnt = 0ULL;
    double id10_b1g00 = 0.0, id10_b1g01 = 0.0, id10_b1g11 = 0.0;
    double ss0 = 0.0, ss1 = 0.0;

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 640) ? 640 : rem;
        ST_retcode err_rc = rf_gather_2fe_r2(vdata, o_base, nb, fv0, fv1, b0, b1, bf0, bf1, bmod);
        if (RF_UNLIKELY(err_rc != 0)) {
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv1, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(b0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(b1, o, &tmp); if (rc) return -(int)rc;
            }
            return -198;
        }
        int bad = 0;
        {
            __m256d macc = _mm256_setzero_pd();
            int k = 0;
            for (; k + 4 <= nb; k += 4) {
                __m256d v0 = _mm256_load_pd(&bf0[k]);
                __m256d v1 = _mm256_load_pd(&bf1[k]);
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(v0, vmv, _CMP_NLT_UQ));
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(v1, vmv, _CMP_NLT_UQ));
                __m256d d0 = _mm256_sub_pd(v0, vfb0);
                __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(d0, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d0, vmax_i32, _CMP_LT_OQ));
                __m128i ci0 = _mm256_cvttpd_epi32(d0);
                ok0 = _mm256_and_pd(ok0, _mm256_cmp_pd(d0, _mm256_cvtepi32_pd(ci0), _CMP_EQ_OQ));
                __m256d d1 = _mm256_sub_pd(v1, vfb1);
                __m256d ok1 = _mm256_and_pd(_mm256_cmp_pd(d1, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d1, vcap1, _CMP_LT_OQ));
                __m128i ci1 = _mm256_cvttpd_epi32(d1);
                ok1 = _mm256_and_pd(ok1, _mm256_cmp_pd(d1, _mm256_cvtepi32_pd(ci1), _CMP_EQ_OQ));
                if (RF_UNLIKELY(_mm256_movemask_pd(ok0) != 0xF || _mm256_movemask_pd(ok1) != 0xF)) { bad = 1; break; }
                _mm_storeu_si128((__m128i *)(codes0 + k), ci0);
                _mm_storeu_si128((__m128i *)(codes1 + k), ci1);
            }
            if (!bad) {
                for (; k < nb; k++) {
                    double v0 = bf0[k], v1 = bf1[k];
                    double d0 = v0 - fb0, d1 = v1 - fb1;
                    if (v0 >= mv || v1 >= mv || isnan(v0) || isnan(v1) || !(d0 >= 0.0 && d0 < 4294967294.0) || !(d1 >= 0.0 && d1 < (double)span1)) { bad = 1; break; }
                    uint32_t c0i = (uint32_t)d0, c1i = (uint32_t)d1;
                    if ((double)c0i != d0 || (double)c1i != d1) { bad = 1; break; }
                    codes0[k] = c0i;
                    codes1[k] = c1i;
                }
                int tot_dbl = nb * 2, i = 0;
                for (; i + 4 <= tot_dbl; i += 4) {
                    __m256d z = _mm256_load_pd(bmod + i);
                    macc = _mm256_or_pd(macc, _mm256_cmp_pd(z, vmv, _CMP_NLT_UQ));
                    vsr_2 = _mm256_fmadd_pd(z, z, vsr_2);
                    __m256d d = _mm256_sub_pd(z, vc0_2);
                    _mm256_store_pd(bmod + i, d);
                    vsd_2 = _mm256_add_pd(vsd_2, d);
                    vsd2_2 = _mm256_fmadd_pd(d, d, vsd2_2);
                    vg01_2 = _mm256_fmadd_pd(d, _mm256_permute_pd(d, 0x5), vg01_2);
                }
                if (i < tot_dbl) {
                    double z0 = bmod[i], z1 = bmod[i + 1];
                    bad |= (z0 >= mv || isnan(z0) || z1 >= mv || isnan(z1));
                    __m128d z = _mm_loadu_pd(bmod + i);
                    __m128d d = _mm_sub_pd(z, vc0_128);
                    _mm_storeu_pd(bmod + i, d);
                    __m256d z256 = _mm256_insertf128_pd(vzero, z, 0);
                    __m256d d256 = _mm256_insertf128_pd(vzero, d, 0);
                    vsr_2 = _mm256_fmadd_pd(z256, z256, vsr_2);
                    vsd_2 = _mm256_add_pd(vsd_2, d256);
                    vsd2_2 = _mm256_fmadd_pd(d256, d256, vsd2_2);
                    vg01_2 = _mm256_fmadd_pd(d256, _mm256_permute_pd(d256, 0x5), vg01_2);
                }
                bad |= (_mm256_movemask_pd(macc) != 0);
            }
        }
        if (RF_UNLIKELY(bad)) { *fault_out = 1; return 0; }

        if (RF_UNLIKELY(!have_seg && nb > 0)) {
            have_seg = 1;
            first_fe0 = (uint64_t)codes0[0];
            seg_fe0 = first_fe0;
        }
        for (int k = 0; k < nb; ) {
            if (RF_LIKELY(seg_k == 0ULL && span1 >= 10u && k + 10 < nb
                    && (uint64_t)codes0[k] == seg_fe0 && (uint64_t)codes0[k + 10] > seg_fe0)) {
                uint32_t c0_32 = (uint32_t)seg_fe0;
                __m256i vt = _mm256_set1_epi32((int)c0_32);
                __m256i v07 = _mm256_loadu_si256((const __m256i *)(codes0 + k));
                __m256i c1_07 = _mm256_loadu_si256((const __m256i *)(codes1 + k));
                if (RF_LIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi32(v07, vt)) == -1
                        && codes0[k + 8] == c0_32 && codes0[k + 9] == c0_32
                        && _mm256_movemask_epi8(_mm256_cmpeq_epi32(c1_07, vid07)) == -1
                        && codes1[k + 8] == 8u && codes1[k + 9] == 9u)) {
                    const double *dp = bmod + (size_t)k * 2u;
                    __m256d d01 = _mm256_loadu_pd(dp);
                    __m256d d23 = _mm256_loadu_pd(dp + 4);
                    __m256d d45 = _mm256_loadu_pd(dp + 8);
                    __m256d d67 = _mm256_loadu_pd(dp + 12);
                    __m256d d89 = _mm256_loadu_pd(dp + 16);
                    vr01 = _mm256_add_pd(vr01, d01);
                    vr23 = _mm256_add_pd(vr23, d23);
                    vr45 = _mm256_add_pd(vr45, d45);
                    vr67 = _mm256_add_pd(vr67, d67);
                    vr89 = _mm256_add_pd(vr89, d89);
                    __m256d sp = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(d01, d23), _mm256_add_pd(d45, d67)), d89);
                    __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(sp), _mm256_extractf128_pd(sp, 1));
                    vmean_sub = _mm_add_pd(vmean_sub, s128);
                    double s0 = _mm_cvtsd_f64(s128);
                    double s1 = _mm_cvtsd_f64(_mm_unpackhi_pd(s128, s128));
                    id10_b1g00 += s0 * s0;
                    id10_b1g01 += s0 * s1;
                    id10_b1g11 += s1 * s1;
                    id10_cnt++;
                    if (RF_UNLIKELY((id10_cnt & 1023ULL) == 0ULL)) {
                        __m128d ms = _mm_mul_pd(vmean_sub, _mm_set1_pd(0.1));
                        __m256d ms4 = _mm256_set_m128d(ms, ms);
                        vr01 = _mm256_sub_pd(vr01, ms4);
                        vr23 = _mm256_sub_pd(vr23, ms4);
                        vr45 = _mm256_sub_pd(vr45, ms4);
                        vr67 = _mm256_sub_pd(vr67, ms4);
                        vr89 = _mm256_sub_pd(vr89, ms4);
                        vmean_sub = _mm_setzero_pd();
                    }
                    g0++;
                    n_obs += 10ULL;
                    last_fe0 = seg_fe0;
                    k += 10;
                    seg_fe0 = (uint64_t)codes0[k];
                    continue;
                }
            }
            uint64_t code0 = (uint64_t)codes0[k];
            if (RF_UNLIKELY(code0 < seg_fe0)) {
                *fault_out = 1; return 0;
            } else if (code0 > seg_fe0) {
                seg_sum[0] = ss0; seg_sum[1] = ss1;
                if (RF_UNLIKELY(rf_stream_2fe_finish_seg(
                    seg_k, drop_singletons, 2, span1, seg_sum, seg_d2, 2, seg_c1, seg_cnt, touched, nt,
                    seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
                    b1_gram, s_11, rhs1, uf) != 0)) {
                    *fault_out = 1; return 0;
                }
                g0++; seg_fe0 = code0; seg_k = 0; nt = 0; seg_mask = 0ULL; ss0 = 0.0; ss1 = 0.0;
                continue;
            }
            uint32_t c1 = codes1[k];
            last_fe0 = code0;
            fe1_cnt[c1]++;
            if (seg_cnt[c1] == 0u) { touched[nt++] = (uint8_t)c1; seg_mask |= (1ULL << c1); }
            seg_cnt[c1]++;
            double d0 = bmod[(size_t)k * 2u], d1 = bmod[(size_t)k * 2u + 1u];
            ss0 += d0; ss1 += d1;
            if (seg_k < 64ULL) {
                seg_c1[seg_k] = (uint8_t)c1;
                seg_d2[(size_t)seg_k * 2u] = d0;
                seg_d2[(size_t)seg_k * 2u + 1u] = d1;
            } else {
                if (RF_UNLIKELY(seg_k == 64ULL)) {
                    for (int p = 0; p < 64; p++) {
                        double *rp = rhs1 + (size_t)seg_c1[p] * 2u;
                        rp[0] += seg_d2[(size_t)p * 2u];
                        rp[1] += seg_d2[(size_t)p * 2u + 1u];
                    }
                }
                rhs1[(size_t)c1 * 2u] += d0;
                rhs1[(size_t)c1 * 2u + 1u] += d1;
            }
            seg_k++; n_obs++; k++;
        }
        o_base += nb;
    }
    if (have_seg && seg_k > 0ULL) {
        seg_sum[0] = ss0; seg_sum[1] = ss1;
        if (RF_UNLIKELY(rf_stream_2fe_finish_seg(
            seg_k, drop_singletons, 2, span1, seg_sum, seg_d2, 2, seg_c1, seg_cnt, touched, nt,
            seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
            b1_gram, s_11, rhs1, uf) != 0)) {
            *fault_out = 1; return 0;
        }
        g0++;
    }
    if (id10_cnt > 0ULL) {
        __m128d ms = _mm_mul_pd(vmean_sub, _mm_set1_pd(0.1));
        __m256d ms4 = _mm256_set_m128d(ms, ms);
        vr01 = _mm256_sub_pd(vr01, ms4);
        vr23 = _mm256_sub_pd(vr23, ms4);
        vr45 = _mm256_sub_pd(vr45, ms4);
        vr67 = _mm256_sub_pd(vr67, ms4);
        vr89 = _mm256_sub_pd(vr89, ms4);
        _mm256_storeu_pd(rhs1 + 0, _mm256_add_pd(_mm256_loadu_pd(rhs1 + 0), vr01));
        _mm256_storeu_pd(rhs1 + 4, _mm256_add_pd(_mm256_loadu_pd(rhs1 + 4), vr23));
        _mm256_storeu_pd(rhs1 + 8, _mm256_add_pd(_mm256_loadu_pd(rhs1 + 8), vr45));
        _mm256_storeu_pd(rhs1 + 12, _mm256_add_pd(_mm256_loadu_pd(rhs1 + 12), vr67));
        _mm256_storeu_pd(rhs1 + 16, _mm256_add_pd(_mm256_loadu_pd(rhs1 + 16), vr89));
        for (int j = 0; j < 10; j++) fe1_cnt[j] += (uint32_t)id10_cnt;
        b1_gram[0] += 0.1 * id10_b1g00;
        b1_gram[1] += 0.1 * id10_b1g01;
        b1_gram[3] += 0.1 * id10_b1g11;
        const uint64_t m10 = 0x3FFULL;
        if (main_comp_mask == 0ULL) {
            for (uint8_t j = 1u; j < 10u; j++) rf_uf_union(uf, 0u, j);
            main_comp_mask = m10;
        } else if ((m10 & main_comp_mask) != m10) {
            for (uint8_t j = 1u; j < 10u; j++) rf_uf_union(uf, 0u, j);
            if ((m10 & main_comp_mask) != 0ULL) main_comp_mask |= m10;
        }
        rf_stream_2fe_flush_ones(m10, 0.1 * (double)id10_cnt, id10_cnt, span1, s_11);
    }
    {
        __m128d sd = _mm_add_pd(_mm256_castpd256_pd128(vsd_2), _mm256_extractf128_pd(vsd_2, 1));
        __m128d sd2 = _mm_add_pd(_mm256_castpd256_pd128(vsd2_2), _mm256_extractf128_pd(vsd2_2, 1));
        __m128d sr = _mm_add_pd(_mm256_castpd256_pd128(vsr_2), _mm256_extractf128_pd(vsr_2, 1));
        __m128d g01 = _mm_add_pd(_mm256_castpd256_pd128(vg01_2), _mm256_extractf128_pd(vg01_2, 1));
        RF_ALIGN32 double tmp[2];
        _mm_store_pd(tmp, sd); sum_d[0] += tmp[0]; sum_d[1] += tmp[1];
        _mm_store_pd(tmp, sd2); sum_d2[0] += tmp[0]; sum_d2[1] += tmp[1]; g_xx[0] += tmp[0]; g_xx[3] += tmp[1];
        _mm_store_pd(tmp, sr); sum_raw2[0] += tmp[0]; sum_raw2[1] += tmp[1];
        g_xx[1] += _mm_cvtsd_f64(g01);
    }
    if (last_ones_cnt > 0ULL) {
        rf_stream_2fe_flush_ones(last_ones_mask, last_ones_invk, last_ones_cnt, span1, s_11);
    }
    rf_stream_2fe_symmetrize_s11(span1, s_11);
    *n_obs_out = n_obs; *g0_out = g0; *first_fe0_out = first_fe0; *last_fe0_out = last_fe0;
    return 0;
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_ols_2fe_small_avx2(
    int o1, int o2,
    int fv0, double fb0,
    int fv1, double fb1, uint32_t span1,
    const int *bv_in, int r, const double *c0_in, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    uint32_t *fe1_cnt, uint8_t *uf,
    double *sum_d, double *sum_d2, double *sum_raw2, double *g_xx, double *b1_gram,
    double *s_11, double *rhs1, uint64_t *fault_out
) {
    if (r == 2) {
        return rf_stream_ols_2fe_small_r2_avx2(
            o1, o2, fv0, fb0, fv1, fb1, span1, bv_in, c0_in, drop_singletons,
            n_obs_out, g0_out, first_fe0_out, last_fe0_out, fe1_cnt, uf,
            sum_d, sum_d2, sum_raw2, g_xx, b1_gram, s_11, rhs1, fault_out);
    }
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int bv[12];
    double c0[12];
    for (int j = 0; j < r; j++) { bv[j] = bv_in[j]; c0[j] = c0_in[j]; }
    RF_ALIGN32 double bf0[64], bf1[64], bmod[64 * 12];
    uint32_t codes0[64], codes1[64];
    double seg_sum[12];
    RF_ALIGN32 double seg_d2[64 * 2];
    RF_ALIGN32 double seg_d[64 * 12];
    uint8_t seg_c1[64];
    uint32_t seg_cnt[64];
    uint8_t touched[64];
    memset(seg_sum, 0, sizeof(seg_sum));
    memset(seg_cnt, 0, sizeof(seg_cnt));
    uint32_t nt = 0;
    int have_seg = 0;
    uint64_t seg_fe0 = 0, seg_k = 0, g0 = 0, n_obs = 0, first_fe0 = 0, last_fe0 = 0;
    uint64_t seg_mask = 0ULL, main_comp_mask = 0ULL, last_ones_mask = 0ULL, last_ones_cnt = 0ULL;
    double last_ones_invk = 0.0;

    const __m256d vmv = _mm256_set1_pd(mv);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vfb0 = _mm256_set1_pd(fb0);
    const __m256d vfb1 = _mm256_set1_pd(fb1);
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0);
    const __m256d vcap1 = _mm256_set1_pd((double)span1);

    const __m128d vc0_128 = (r == 2) ? _mm_loadu_pd(c0) : _mm_setzero_pd();
    const __m256d vc0_2 = _mm256_broadcast_pd(&vc0_128);
    __m256d vsd_2 = _mm256_setzero_pd(), vsd2_2 = _mm256_setzero_pd();
    __m256d vsr_2 = _mm256_setzero_pd(), vg01_2 = _mm256_setzero_pd();

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        ST_retcode err_rc = 0;
        if (r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv1, o, &bf1[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv1, o, &bf1[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv1, o, &tmp); if (rc) return -(int)rc;
                for (int j = 0; j < r; j++) { rc = vdata(bv[j], o, &tmp); if (rc) return -(int)rc; }
            }
            return -198;
        }
        int bad = 0;
        {
            __m256d macc = _mm256_setzero_pd();
            int k = 0;
            for (; k + 4 <= nb; k += 4) {
                __m256d v0 = _mm256_load_pd(&bf0[k]);
                __m256d v1 = _mm256_load_pd(&bf1[k]);
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(v0, vmv, _CMP_NLT_UQ));
                macc = _mm256_or_pd(macc, _mm256_cmp_pd(v1, vmv, _CMP_NLT_UQ));
                __m256d d0 = _mm256_sub_pd(v0, vfb0);
                __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(d0, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d0, vmax_i32, _CMP_LT_OQ));
                __m128i ci0 = _mm256_cvttpd_epi32(d0);
                ok0 = _mm256_and_pd(ok0, _mm256_cmp_pd(d0, _mm256_cvtepi32_pd(ci0), _CMP_EQ_OQ));
                __m256d d1 = _mm256_sub_pd(v1, vfb1);
                __m256d ok1 = _mm256_and_pd(_mm256_cmp_pd(d1, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d1, vcap1, _CMP_LT_OQ));
                __m128i ci1 = _mm256_cvttpd_epi32(d1);
                ok1 = _mm256_and_pd(ok1, _mm256_cmp_pd(d1, _mm256_cvtepi32_pd(ci1), _CMP_EQ_OQ));
                if (RF_UNLIKELY(_mm256_movemask_pd(ok0) != 0xF || _mm256_movemask_pd(ok1) != 0xF)) { bad = 1; break; }
                _mm_storeu_si128((__m128i *)(codes0 + k), ci0);
                _mm_storeu_si128((__m128i *)(codes1 + k), ci1);
            }
            if (!bad) {
                for (; k < nb; k++) {
                    double v0 = bf0[k], v1 = bf1[k];
                    double d0 = v0 - fb0, d1 = v1 - fb1;
                    if (v0 >= mv || v1 >= mv || isnan(v0) || isnan(v1) || !(d0 >= 0.0 && d0 < 4294967294.0) || !(d1 >= 0.0 && d1 < (double)span1)) { bad = 1; break; }
                    uint32_t c0i = (uint32_t)d0, c1i = (uint32_t)d1;
                    if ((double)c0i != d0 || (double)c1i != d1) { bad = 1; break; }
                    codes0[k] = c0i;
                    codes1[k] = c1i;
                }
                int tot_dbl = nb * r, i = 0;
                for (; i + 4 <= tot_dbl; i += 4) {
                    macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ));
                }
                for (; i < tot_dbl; i++) bad |= (bmod[i] >= mv || isnan(bmod[i]));
                bad |= (_mm256_movemask_pd(macc) != 0);
            }
        }
        if (RF_UNLIKELY(bad)) { *fault_out = 1; return 0; }

        if (r == 2) {
            int k2 = 0;
            for (; k2 + 2 <= nb; k2 += 2) {
                __m256d z = _mm256_load_pd(bmod + (size_t)k2 * 2u);
                vsr_2 = _mm256_fmadd_pd(z, z, vsr_2);
                __m256d d = _mm256_sub_pd(z, vc0_2);
                _mm256_store_pd(bmod + (size_t)k2 * 2u, d);
                vsd_2 = _mm256_add_pd(vsd_2, d);
                vsd2_2 = _mm256_fmadd_pd(d, d, vsd2_2);
                vg01_2 = _mm256_fmadd_pd(d, _mm256_permute_pd(d, 0x5), vg01_2);
            }
            if (k2 < nb) {
                __m128d z = _mm_loadu_pd(bmod + (size_t)k2 * 2u);
                __m128d d = _mm_sub_pd(z, vc0_128);
                _mm_storeu_pd(bmod + (size_t)k2 * 2u, d);
                __m256d z256 = _mm256_insertf128_pd(vzero, z, 0);
                __m256d d256 = _mm256_insertf128_pd(vzero, d, 0);
                vsr_2 = _mm256_fmadd_pd(z256, z256, vsr_2);
                vsd_2 = _mm256_add_pd(vsd_2, d256);
                vsd2_2 = _mm256_fmadd_pd(d256, d256, vsd2_2);
                vg01_2 = _mm256_fmadd_pd(d256, _mm256_permute_pd(d256, 0x5), vg01_2);
            }
            double ss0 = seg_sum[0], ss1 = seg_sum[1];
            for (int k = 0; k < nb; k++) {
                uint64_t code0 = (uint64_t)codes0[k];
                uint32_t c1 = codes1[k];
                if (!have_seg) {
                    have_seg = 1; first_fe0 = code0; seg_fe0 = code0;
                } else if (RF_UNLIKELY(code0 < seg_fe0)) {
                    *fault_out = 1; return 0;
                } else if (code0 > seg_fe0) {
                    seg_sum[0] = ss0; seg_sum[1] = ss1;
                    if (RF_UNLIKELY(rf_stream_2fe_finish_seg(
                        seg_k, drop_singletons, 2, span1, seg_sum, seg_d2, 2, seg_c1, seg_cnt, touched, nt,
                        seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
                        b1_gram, s_11, rhs1, uf) != 0)) {
                        *fault_out = 1; return 0;
                    }
                    g0++; seg_fe0 = code0; seg_k = 0; nt = 0; seg_mask = 0ULL; ss0 = 0.0; ss1 = 0.0;
                }
                last_fe0 = code0;
                fe1_cnt[c1]++;
                if (seg_cnt[c1] == 0u) { touched[nt++] = (uint8_t)c1; seg_mask |= (1ULL << c1); }
                seg_cnt[c1]++;
                double d0 = bmod[(size_t)k * 2u], d1 = bmod[(size_t)k * 2u + 1u];
                ss0 += d0; ss1 += d1;
                if (seg_k < 64ULL) {
                    seg_c1[seg_k] = (uint8_t)c1;
                    seg_d2[(size_t)seg_k * 2u] = d0;
                    seg_d2[(size_t)seg_k * 2u + 1u] = d1;
                } else {
                    if (RF_UNLIKELY(seg_k == 64ULL)) {
                        for (int p = 0; p < 64; p++) {
                            double *rp = rhs1 + (size_t)seg_c1[p] * 2u;
                            rp[0] += seg_d2[(size_t)p * 2u];
                            rp[1] += seg_d2[(size_t)p * 2u + 1u];
                        }
                    }
                    rhs1[(size_t)c1 * 2u] += d0;
                    rhs1[(size_t)c1 * 2u + 1u] += d1;
                }
                seg_k++; n_obs++;
            }
            seg_sum[0] = ss0; seg_sum[1] = ss1;
        } else {
            for (int k = 0; k < nb; k++) {
                uint64_t code0 = (uint64_t)codes0[k];
                uint32_t c1 = codes1[k];
                if (!have_seg) {
                    have_seg = 1; first_fe0 = code0; seg_fe0 = code0;
                } else if (RF_UNLIKELY(code0 < seg_fe0)) {
                    *fault_out = 1; return 0;
                } else if (code0 > seg_fe0) {
                    if (RF_UNLIKELY(rf_stream_2fe_finish_seg(
                        seg_k, drop_singletons, r, span1, seg_sum, seg_d, 12, seg_c1, seg_cnt, touched, nt,
                        seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
                        b1_gram, s_11, rhs1, uf) != 0)) {
                        *fault_out = 1; return 0;
                    }
                    g0++; seg_fe0 = code0; seg_k = 0; nt = 0; seg_mask = 0ULL; memset(seg_sum, 0, sizeof(seg_sum));
                }
                last_fe0 = code0;
                fe1_cnt[c1]++;
                if (seg_cnt[c1] == 0u) { touched[nt++] = (uint8_t)c1; seg_mask |= (1ULL << c1); }
                seg_cnt[c1]++;
                const double *zp = bmod + (size_t)k * (size_t)r;
                double d_row[12];
                for (int j = 0; j < r; j++) {
                    double zv = zp[j];
                    double dv = zv - c0[j];
                    d_row[j] = dv;
                    sum_d[j] += dv; sum_d2[j] += dv * dv; sum_raw2[j] += zv * zv; seg_sum[j] += dv;
                }
                for (int a = 0; a < r; a++) {
                    double da = d_row[a];
                    double *gr = g_xx + (size_t)a * (size_t)r;
                    for (int b = a; b < r; b++) gr[b] += da * d_row[b];
                }
                if (seg_k < 64ULL) {
                    seg_c1[seg_k] = (uint8_t)c1;
                    for (int j = 0; j < r; j++) seg_d[(size_t)seg_k * 12u + (size_t)j] = d_row[j];
                } else {
                    if (RF_UNLIKELY(seg_k == 64ULL)) {
                        for (int p = 0; p < 64; p++) {
                            double *rp = rhs1 + (size_t)seg_c1[p] * (size_t)r;
                            const double *dp = seg_d + (size_t)p * 12u;
                            for (int j = 0; j < r; j++) rp[j] += dp[j];
                        }
                    }
                    double *rp = rhs1 + (size_t)c1 * (size_t)r;
                    for (int j = 0; j < r; j++) rp[j] += d_row[j];
                }
                seg_k++; n_obs++;
            }
        }
        o_base += nb;
    }
    if (have_seg) {
        const double *sd_ptr = (r == 2) ? seg_d2 : seg_d;
        int sd_stride = (r == 2) ? 2 : 12;
        if (RF_UNLIKELY(rf_stream_2fe_finish_seg(
            seg_k, drop_singletons, r, span1, seg_sum, sd_ptr, sd_stride, seg_c1, seg_cnt, touched, nt,
            seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
            b1_gram, s_11, rhs1, uf) != 0)) {
            *fault_out = 1; return 0;
        }
        g0++;
    }
    if (r == 2) {
        __m128d sd = _mm_add_pd(_mm256_castpd256_pd128(vsd_2), _mm256_extractf128_pd(vsd_2, 1));
        __m128d sd2 = _mm_add_pd(_mm256_castpd256_pd128(vsd2_2), _mm256_extractf128_pd(vsd2_2, 1));
        __m128d sr = _mm_add_pd(_mm256_castpd256_pd128(vsr_2), _mm256_extractf128_pd(vsr_2, 1));
        __m128d g01 = _mm_add_pd(_mm256_castpd256_pd128(vg01_2), _mm256_extractf128_pd(vg01_2, 1));
        RF_ALIGN32 double tmp[2];
        _mm_store_pd(tmp, sd); sum_d[0] += tmp[0]; sum_d[1] += tmp[1];
        _mm_store_pd(tmp, sd2); sum_d2[0] += tmp[0]; sum_d2[1] += tmp[1]; g_xx[0] += tmp[0]; g_xx[3] += tmp[1];
        _mm_store_pd(tmp, sr); sum_raw2[0] += tmp[0]; sum_raw2[1] += tmp[1];
        g_xx[1] += _mm_cvtsd_f64(g01);
    }
    if (last_ones_cnt > 0ULL) {
        rf_stream_2fe_flush_ones(last_ones_mask, last_ones_invk, last_ones_cnt, span1, s_11);
    }
    rf_stream_2fe_symmetrize_s11(span1, s_11);
    *n_obs_out = n_obs; *g0_out = g0; *first_fe0_out = first_fe0; *last_fe0_out = last_fe0;
    return 0;
}
#endif

static RF_NOINLINE int rf_stream_ols_2fe_small_scalar(
    int o1, int o2,
    int fv0, double fb0,
    int fv1, double fb1, uint32_t span1,
    const int *bv, int r, const double *c0, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    uint32_t *fe1_cnt, uint8_t *uf,
    double *sum_d, double *sum_d2, double *sum_raw2, double *g_xx, double *b1_gram,
    double *s_11, double *rhs1, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    double seg_sum[12];
    double seg_d[64 * 12];
    uint8_t seg_c1[64];
    uint32_t seg_cnt[64];
    uint8_t touched[64];
    memset(seg_sum, 0, sizeof(seg_sum));
    memset(seg_cnt, 0, sizeof(seg_cnt));
    uint32_t nt = 0;
    int have_seg = 0;
    uint64_t seg_fe0 = 0, seg_k = 0, g0 = 0, n_obs = 0, first_fe0 = 0, last_fe0 = 0;
    uint64_t seg_mask = 0ULL, main_comp_mask = 0ULL, last_ones_mask = 0ULL, last_ones_cnt = 0ULL;
    double last_ones_invk = 0.0;
    double z[12], d_row[12];
    for (int o = o1; o <= o2; o++) {
        ST_double v0, v1;
        ST_retcode rc = vdata(fv0, o, &v0); if (rc) return -(int)rc;
        rc = vdata(fv1, o, &v1); if (rc) return -(int)rc;
        if (v0 >= mv || v1 >= mv || isnan(v0) || isnan(v1)) { *fault_out = 1; return 0; }
        double df0 = v0 - fb0, df1 = v1 - fb1;
        if (!(df0 >= 0.0 && df0 < 4294967294.0) || !(df1 >= 0.0 && df1 < (double)span1)) { *fault_out = 1; return 0; }
        uint32_t code0 = (uint32_t)df0, c1 = (uint32_t)df1;
        if ((double)code0 != df0 || (double)c1 != df1) { *fault_out = 1; return 0; }
        for (int j = 0; j < r; j++) {
            rc = vdata(bv[j], o, &z[j]); if (rc) return -(int)rc;
            if (z[j] >= mv || isnan(z[j])) { *fault_out = 1; return 0; }
        }
        if (!have_seg) {
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0;
        } else if ((uint64_t)code0 < seg_fe0) {
            *fault_out = 1; return 0;
        } else if ((uint64_t)code0 > seg_fe0) {
            if (rf_stream_2fe_finish_seg(
                seg_k, drop_singletons, r, span1, seg_sum, seg_d, 12, seg_c1, seg_cnt, touched, nt,
                seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
                b1_gram, s_11, rhs1, uf) != 0) {
                *fault_out = 1; return 0;
            }
            g0++; seg_fe0 = code0; seg_k = 0; nt = 0; seg_mask = 0ULL; memset(seg_sum, 0, sizeof(seg_sum));
        }
        last_fe0 = code0;
        fe1_cnt[c1]++;
        if (seg_cnt[c1] == 0u) { touched[nt++] = (uint8_t)c1; seg_mask |= (1ULL << c1); }
        seg_cnt[c1]++;
        for (int j = 0; j < r; j++) {
            double dv = z[j] - c0[j];
            d_row[j] = dv;
            sum_d[j] += dv; sum_d2[j] += dv * dv; sum_raw2[j] += z[j] * z[j]; seg_sum[j] += dv;
        }
        for (int a = 0; a < r; a++) {
            double da = d_row[a];
            double *gr = g_xx + (size_t)a * (size_t)r;
            for (int b = a; b < r; b++) gr[b] += da * d_row[b];
        }
        if (seg_k < 64ULL) {
            seg_c1[seg_k] = (uint8_t)c1;
            for (int j = 0; j < r; j++) seg_d[(size_t)seg_k * 12u + (size_t)j] = d_row[j];
        } else {
            if (seg_k == 64ULL) {
                for (int p = 0; p < 64; p++) {
                    double *rp = rhs1 + (size_t)seg_c1[p] * (size_t)r;
                    const double *dp = seg_d + (size_t)p * 12u;
                    for (int j = 0; j < r; j++) rp[j] += dp[j];
                }
            }
            double *rp = rhs1 + (size_t)c1 * (size_t)r;
            for (int j = 0; j < r; j++) rp[j] += d_row[j];
        }
        seg_k++; n_obs++;
    }
    if (have_seg) {
        if (rf_stream_2fe_finish_seg(
            seg_k, drop_singletons, r, span1, seg_sum, seg_d, 12, seg_c1, seg_cnt, touched, nt,
            seg_mask, &main_comp_mask, &last_ones_mask, &last_ones_cnt, &last_ones_invk,
            b1_gram, s_11, rhs1, uf) != 0) {
            *fault_out = 1; return 0;
        }
        g0++;
    }
    if (last_ones_cnt > 0ULL) {
        rf_stream_2fe_flush_ones(last_ones_mask, last_ones_invk, last_ones_cnt, span1, s_11);
    }
    rf_stream_2fe_symmetrize_s11(span1, s_11);
    *n_obs_out = n_obs; *g0_out = g0; *first_fe0_out = first_fe0; *last_fe0_out = last_fe0;
    return 0;
}

RF_HIDDEN int rf_stream_ols_2fe_small(
    int o1, int o2,
    int fv0, double fb0,
    int fv1, double fb1, uint32_t span1,
    const int *bv, int r, const double *c0, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    uint32_t *fe1_cnt, uint8_t *uf,
    double *sum_d, double *sum_d2, double *sum_raw2, double *g_xx, double *b1_gram,
    double *s_11, double *rhs1, uint64_t *fault_out
) {
    if (r <= 0 || r > 12 || span1 == 0u || span1 > 64u) return -198;
    *fault_out = 0; *n_obs_out = 0; *g0_out = 0; *first_fe0_out = 0; *last_fe0_out = 0;
    for (uint32_t c = 0; c < span1; c++) uf[c] = (uint8_t)c;
    if (o2 < o1) return 0;
#if RF_HAVE_X86_AVX2
    if (rf_has_avx2()) {
        return rf_stream_ols_2fe_small_avx2(
            o1, o2, fv0, fb0, fv1, fb1, span1, bv, r, c0, drop_singletons,
            n_obs_out, g0_out, first_fe0_out, last_fe0_out, fe1_cnt, uf,
            sum_d, sum_d2, sum_raw2, g_xx, b1_gram, s_11, rhs1, fault_out
        );
    }
#endif
    return rf_stream_ols_2fe_small_scalar(
        o1, o2, fv0, fb0, fv1, fb1, span1, bv, r, c0, drop_singletons,
        n_obs_out, g0_out, first_fe0_out, last_fe0_out, fe1_cnt, uf,
        sum_d, sum_d2, sum_raw2, g_xx, b1_gram, s_11, rhs1, fault_out
    );
}

static inline int rf_stream_3fe_finish_seg(
    uint64_t seg_start_c,
    uint64_t seg_k,
    int drop_singletons,
    int want_gram,
    int r,
    int r_pad,
    const double *c0,
    const double *seg_sum,
    const double *seg_d,
    const uint8_t *seg_cs,
    const uint32_t *seg_cl,
    const uint32_t *fu_s,
    const uint32_t *fu_l,
    double *b1_gram,
    double *b1sq,
    double *rhs_s,
    double *rhs_l
) {
    if (RF_UNLIKELY(drop_singletons && seg_k == 1ULL)) return -1;
    double inv_k = 1.0 / (double)seg_k;
    if (want_gram) {
        for (int a = 0; a < r; a++) {
            double sa = inv_k * seg_sum[a];
            double *bg_row = b1_gram + (size_t)a * (size_t)r;
            for (int b = a; b < r; b++) bg_row[b] += sa * seg_sum[b];
        }
    }
    double seg_mean[12];
    double kd = (double)seg_k;
    for (int j = 0; j < r; j++) {
        double raw_b1 = seg_sum[j] + kd * c0[j];
        b1sq[j] += inv_k * raw_b1 * raw_b1;
        seg_mean[j] = inv_k * seg_sum[j];
    }
    if (seg_k <= 64ULL) {
        int nk = (int)seg_k;
        for (int p = 0; p < nk; p++) {
            double *rs = rhs_s + (size_t)seg_cs[p] * (size_t)r_pad;
            double *rl = rhs_l + (size_t)seg_cl[p] * (size_t)r_pad;
            const double *dp = seg_d + (size_t)p * 12u;
            for (int j = 0; j < r; j++) {
                double dz = dp[j] - seg_mean[j];
                rs[j] += dz;
                rl[j] += dz;
            }
        }
    } else {
        for (uint64_t p = seg_start_c; p < seg_start_c + seg_k; p++) {
            double *rs = rhs_s + (size_t)fu_s[p] * (size_t)r_pad;
            double *rl = rhs_l + (size_t)fu_l[p] * (size_t)r_pad;
            for (int j = 0; j < r; j++) {
                rs[j] -= seg_mean[j];
                rl[j] -= seg_mean[j];
            }
        }
    }
    return 0;
}

#if RF_HAVE_X86_AVX2
static RF_NOINLINE __attribute__((target("avx2,fma"))) void rf_syrk_gd_buf(
    const double * restrict p_base,
    int nb,
    int r,
    double * restrict gxx_pad
) {
    if (r >= 8) {
        /* Fused Strip 0 (cols 0..4, rows 0..4) + Strip 1 (cols 4..8, rows 0..8): 12 acc, 0 spills, 1 pass. */
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(), a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d b0 = _mm256_setzero_pd(), b1 = _mm256_setzero_pd(), b2 = _mm256_setzero_pd(), b3 = _mm256_setzero_pd();
        __m256d b4 = _mm256_setzero_pd(), b5 = _mm256_setzero_pd(), b6 = _mm256_setzero_pd(), b7 = _mm256_setzero_pd();
        const double *p = p_base;
        for (int k = 0; k < nb; k++, p += 12) {
            __m256d v0 = _mm256_load_pd(p);
            __m256d v1 = _mm256_load_pd(p + 4);
            __m256d s;
            s = _mm256_broadcast_sd(p + 0); a0 = _mm256_fmadd_pd(s, v0, a0); b0 = _mm256_fmadd_pd(s, v1, b0);
            s = _mm256_broadcast_sd(p + 1); a1 = _mm256_fmadd_pd(s, v0, a1); b1 = _mm256_fmadd_pd(s, v1, b1);
            s = _mm256_broadcast_sd(p + 2); a2 = _mm256_fmadd_pd(s, v0, a2); b2 = _mm256_fmadd_pd(s, v1, b2);
            s = _mm256_broadcast_sd(p + 3); a3 = _mm256_fmadd_pd(s, v0, a3); b3 = _mm256_fmadd_pd(s, v1, b3);
            b4 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 4), v1, b4);
            b5 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 5), v1, b5);
            b6 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 6), v1, b6);
            b7 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 7), v1, b7);
        }
        _mm256_store_pd(gxx_pad + 0 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 12), a0));
        _mm256_store_pd(gxx_pad + 1 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 12), a1));
        _mm256_store_pd(gxx_pad + 2 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 12), a2));
        _mm256_store_pd(gxx_pad + 3 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 12), a3));
        _mm256_store_pd(gxx_pad + 0 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 12 + 4), b0));
        _mm256_store_pd(gxx_pad + 1 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 12 + 4), b1));
        _mm256_store_pd(gxx_pad + 2 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 12 + 4), b2));
        _mm256_store_pd(gxx_pad + 3 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 12 + 4), b3));
        _mm256_store_pd(gxx_pad + 4 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 4 * 12 + 4), b4));
        _mm256_store_pd(gxx_pad + 5 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 5 * 12 + 4), b5));
        _mm256_store_pd(gxx_pad + 6 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 6 * 12 + 4), b6));
        _mm256_store_pd(gxx_pad + 7 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 7 * 12 + 4), b7));
    } else if (r == 6) {
        /* Fused Strip 0 + Strip 1 for r == 6: 10 acc, 0 spills, 1 pass. */
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(), a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d b0 = _mm256_setzero_pd(), b1 = _mm256_setzero_pd(), b2 = _mm256_setzero_pd();
        __m256d b3 = _mm256_setzero_pd(), b4 = _mm256_setzero_pd(), b5 = _mm256_setzero_pd();
        const double *p = p_base;
        for (int k = 0; k < nb; k++, p += 12) {
            __m256d v0 = _mm256_load_pd(p);
            __m256d v1 = _mm256_load_pd(p + 4);
            __m256d s;
            s = _mm256_broadcast_sd(p + 0); a0 = _mm256_fmadd_pd(s, v0, a0); b0 = _mm256_fmadd_pd(s, v1, b0);
            s = _mm256_broadcast_sd(p + 1); a1 = _mm256_fmadd_pd(s, v0, a1); b1 = _mm256_fmadd_pd(s, v1, b1);
            s = _mm256_broadcast_sd(p + 2); a2 = _mm256_fmadd_pd(s, v0, a2); b2 = _mm256_fmadd_pd(s, v1, b2);
            s = _mm256_broadcast_sd(p + 3); a3 = _mm256_fmadd_pd(s, v0, a3); b3 = _mm256_fmadd_pd(s, v1, b3);
            b4 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 4), v1, b4);
            b5 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 5), v1, b5);
        }
        _mm256_store_pd(gxx_pad + 0 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 12), a0));
        _mm256_store_pd(gxx_pad + 1 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 12), a1));
        _mm256_store_pd(gxx_pad + 2 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 12), a2));
        _mm256_store_pd(gxx_pad + 3 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 12), a3));
        _mm256_store_pd(gxx_pad + 0 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 12 + 4), b0));
        _mm256_store_pd(gxx_pad + 1 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 12 + 4), b1));
        _mm256_store_pd(gxx_pad + 2 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 12 + 4), b2));
        _mm256_store_pd(gxx_pad + 3 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 12 + 4), b3));
        _mm256_store_pd(gxx_pad + 4 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 4 * 12 + 4), b4));
        _mm256_store_pd(gxx_pad + 5 * 12 + 4, _mm256_add_pd(_mm256_load_pd(gxx_pad + 5 * 12 + 4), b5));
    } else {
        {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd(), c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
            const double *p = p_base;
            for (int k = 0; k < nb; k++, p += 12) {
                __m256d vb = _mm256_load_pd(p);
                c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 0), vb, c0);
                c1 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 1), vb, c1);
                c2 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 2), vb, c2);
                c3 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 3), vb, c3);
            }
            _mm256_store_pd(gxx_pad + 0 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 12), c0));
            _mm256_store_pd(gxx_pad + 1 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 12), c1));
            _mm256_store_pd(gxx_pad + 2 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 12), c2));
            _mm256_store_pd(gxx_pad + 3 * 12, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 12), c3));
        }
        if (r > 4) {
            for (int a = 0; a < r; a++) {
                __m256d ca = _mm256_setzero_pd();
                const double *p = p_base;
                for (int k = 0; k < nb; k++, p += 12) ca = _mm256_fmadd_pd(_mm256_broadcast_sd(p + a), _mm256_load_pd(p + 4), ca);
                _mm256_store_pd(gxx_pad + (size_t)a * 12u + 4u, _mm256_add_pd(_mm256_load_pd(gxx_pad + (size_t)a * 12u + 4u), ca));
            }
        }
    }
    if (r > 8) {
        /* Strip 2: cols 8..12, rows a = 0..r. */
        if (r == 11) {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd(), c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
            __m256d c4 = _mm256_setzero_pd(), c5 = _mm256_setzero_pd(), c6 = _mm256_setzero_pd(), c7 = _mm256_setzero_pd();
            __m256d c8 = _mm256_setzero_pd(), c9 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
            const double *p = p_base;
            for (int k = 0; k < nb; k++, p += 12) {
                __m256d vb = _mm256_load_pd(p + 8);
                c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 0), vb, c0);
                c1 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 1), vb, c1);
                c2 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 2), vb, c2);
                c3 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 3), vb, c3);
                c4 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 4), vb, c4);
                c5 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 5), vb, c5);
                c6 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 6), vb, c6);
                c7 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 7), vb, c7);
                c8 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 8), vb, c8);
                c9 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 9), vb, c9);
                c10 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 10), vb, c10);
            }
            _mm256_store_pd(gxx_pad + 0 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 12 + 8), c0));
            _mm256_store_pd(gxx_pad + 1 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 12 + 8), c1));
            _mm256_store_pd(gxx_pad + 2 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 12 + 8), c2));
            _mm256_store_pd(gxx_pad + 3 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 12 + 8), c3));
            _mm256_store_pd(gxx_pad + 4 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 4 * 12 + 8), c4));
            _mm256_store_pd(gxx_pad + 5 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 5 * 12 + 8), c5));
            _mm256_store_pd(gxx_pad + 6 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 6 * 12 + 8), c6));
            _mm256_store_pd(gxx_pad + 7 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 7 * 12 + 8), c7));
            _mm256_store_pd(gxx_pad + 8 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 8 * 12 + 8), c8));
            _mm256_store_pd(gxx_pad + 9 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 9 * 12 + 8), c9));
            _mm256_store_pd(gxx_pad + 10 * 12 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 10 * 12 + 8), c10));
        } else {
            for (int a = 0; a < r; a++) {
                __m256d ca = _mm256_setzero_pd();
                const double *p = p_base;
                for (int k = 0; k < nb; k++, p += 12) ca = _mm256_fmadd_pd(_mm256_broadcast_sd(p + a), _mm256_load_pd(p + 8), ca);
                _mm256_store_pd(gxx_pad + (size_t)a * 12u + 8u, _mm256_add_pd(_mm256_load_pd(gxx_pad + (size_t)a * 12u + 8u), ca));
            }
        }
    }
}

static inline __attribute__((always_inline, target("avx2,fma"))) int rf_stream_3fe_finish_seg_avx2(
    uint64_t seg_start_c,
    uint64_t seg_k,
    int drop_singletons,
    int want_gram,
    int r,
    int r_pad,
    const double * restrict c0p,
    __m256d ss0,
    __m256d ss1,
    __m256d ss2,
    const double * restrict seg_d,
    const uint32_t * restrict seg_cs,
    const uint32_t * restrict seg_cl,
    const uint32_t * restrict fu_s,
    const uint32_t * restrict fu_l,
    double * restrict b1g_pad,
    double * restrict b1sq_p,
    double * restrict rhs_s,
    double * restrict rhs_l
) {
    if (RF_UNLIKELY(drop_singletons && seg_k == 1ULL)) return -1;
    double inv_k = (seg_k == 10ULL) ? 0.1 : (1.0 / (double)seg_k);
    __m256d inv_kv = _mm256_set1_pd(inv_k);
    __m256d kdv = _mm256_set1_pd((double)seg_k);
    __m256d m0 = _mm256_mul_pd(ss0, inv_kv);
    __m256d r0 = _mm256_fmadd_pd(kdv, _mm256_load_pd(c0p), ss0);
    _mm256_store_pd(b1sq_p, _mm256_fmadd_pd(_mm256_mul_pd(inv_kv, r0), r0, _mm256_load_pd(b1sq_p)));

    __m256d m1 = _mm256_setzero_pd();
    __m256d m2 = _mm256_setzero_pd();
    if (r > 4) {
        m1 = _mm256_mul_pd(ss1, inv_kv);
        __m256d r1 = _mm256_fmadd_pd(kdv, _mm256_load_pd(c0p + 4), ss1);
        _mm256_store_pd(b1sq_p + 4, _mm256_fmadd_pd(_mm256_mul_pd(inv_kv, r1), r1, _mm256_load_pd(b1sq_p + 4)));
    }
    if (r > 8) {
        m2 = _mm256_mul_pd(ss2, inv_kv);
        __m256d r2 = _mm256_fmadd_pd(kdv, _mm256_load_pd(c0p + 8), ss2);
        _mm256_store_pd(b1sq_p + 8, _mm256_fmadd_pd(_mm256_mul_pd(inv_kv, r2), r2, _mm256_load_pd(b1sq_p + 8)));
    }
    if (want_gram) {
        RF_ALIGN32 double seg_mean[12];
        _mm256_store_pd(seg_mean, m0);
        if (r > 4) _mm256_store_pd(seg_mean + 4, m1);
        if (r > 8) _mm256_store_pd(seg_mean + 8, m2);
        for (int a = 0; a < 4; a++) {
            __m256d sa = _mm256_broadcast_sd(seg_mean + a);
            double * restrict br = b1g_pad + (size_t)a * 12u;
            _mm256_store_pd(br, _mm256_fmadd_pd(sa, ss0, _mm256_load_pd(br)));
            if (r > 4) _mm256_store_pd(br + 4, _mm256_fmadd_pd(sa, ss1, _mm256_load_pd(br + 4)));
            if (r > 8) _mm256_store_pd(br + 8, _mm256_fmadd_pd(sa, ss2, _mm256_load_pd(br + 8)));
        }
        if (r > 4) {
            int a_hi = (r < 8) ? r : 8;
            for (int a = 4; a < a_hi; a++) {
                __m256d sa = _mm256_broadcast_sd(seg_mean + a);
                double * restrict br = b1g_pad + (size_t)a * 12u;
                _mm256_store_pd(br + 4, _mm256_fmadd_pd(sa, ss1, _mm256_load_pd(br + 4)));
                if (r > 8) _mm256_store_pd(br + 8, _mm256_fmadd_pd(sa, ss2, _mm256_load_pd(br + 8)));
            }
        }
        if (r > 8) {
            for (int a = 8; a < r; a++) {
                __m256d sa = _mm256_broadcast_sd(seg_mean + a);
                double * restrict br = b1g_pad + (size_t)a * 12u;
                _mm256_store_pd(br + 8, _mm256_fmadd_pd(sa, ss2, _mm256_load_pd(br + 8)));
            }
        }
    }
    if (RF_LIKELY(seg_k <= 100ULL)) {
        int nk = (int)seg_k;
        if (r_pad == 12) {
            for (int p = 0; p < nk; p++) {
                const double * restrict rl_pf = rhs_l + (size_t)seg_cl[p + 8] * 12u;
                _mm_prefetch((const char *)rl_pf, _MM_HINT_T0);
                _mm_prefetch((const char *)(rl_pf + 8), _MM_HINT_T0);
                double * restrict rs = rhs_s + (size_t)seg_cs[p] * 12u;
                double * restrict rl = rhs_l + (size_t)seg_cl[p] * 12u;
                const double * restrict dp = seg_d + (size_t)p * 12u;
                __m256d d0 = _mm256_sub_pd(_mm256_load_pd(dp), m0);
                __m256d d1 = _mm256_sub_pd(_mm256_load_pd(dp + 4), m1);
                __m256d d2 = _mm256_sub_pd(_mm256_load_pd(dp + 8), m2);
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), d0));
                _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), d1));
                _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), d2));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
                _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), d1));
                _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), d2));
            }
        } else if (r_pad == 8) {
            for (int p = 0; p < nk; p++) {
                _mm_prefetch((const char *)(rhs_l + (size_t)seg_cl[p + 8] * 8u), _MM_HINT_T0);
                double * restrict rs = rhs_s + (size_t)seg_cs[p] * 8u;
                double * restrict rl = rhs_l + (size_t)seg_cl[p] * 8u;
                const double * restrict dp = seg_d + (size_t)p * 12u;
                __m256d d0 = _mm256_sub_pd(_mm256_load_pd(dp), m0);
                __m256d d1 = _mm256_sub_pd(_mm256_load_pd(dp + 4), m1);
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), d0));
                _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), d1));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
                _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), d1));
            }
        } else {
            for (int p = 0; p < nk; p++) {
                _mm_prefetch((const char *)(rhs_l + (size_t)seg_cl[p + 8] * 4u), _MM_HINT_T0);
                double * restrict rs = rhs_s + (size_t)seg_cs[p] * 4u;
                double * restrict rl = rhs_l + (size_t)seg_cl[p] * 4u;
                __m256d d0 = _mm256_sub_pd(_mm256_load_pd(seg_d + (size_t)p * 12u), m0);
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), d0));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
            }
        }
    } else {
        for (uint64_t p = seg_start_c; p < seg_start_c + seg_k; p++) {
            double * restrict rs = rhs_s + (size_t)fu_s[p] * (size_t)r_pad;
            double * restrict rl = rhs_l + (size_t)fu_l[p] * (size_t)r_pad;
            _mm256_storeu_pd(rs, _mm256_sub_pd(_mm256_loadu_pd(rs), m0));
            _mm256_storeu_pd(rl, _mm256_sub_pd(_mm256_loadu_pd(rl), m0));
            if (r > 4) {
                _mm256_storeu_pd(rs + 4, _mm256_sub_pd(_mm256_loadu_pd(rs + 4), m1));
                _mm256_storeu_pd(rl + 4, _mm256_sub_pd(_mm256_loadu_pd(rl + 4), m1));
            }
            if (r > 8) {
                _mm256_storeu_pd(rs + 8, _mm256_sub_pd(_mm256_loadu_pd(rs + 8), m2));
                _mm256_storeu_pd(rl + 8, _mm256_sub_pd(_mm256_loadu_pd(rl + 8), m2));
            }
        }
    }
    return 0;
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_finish_seg_avx2_cold(
    uint64_t seg_start_c,
    uint64_t seg_k,
    int drop_singletons,
    int want_gram,
    int r,
    int r_pad,
    const double * restrict c0p,
    const double * restrict seg_sum,
    const double * restrict seg_d,
    const uint32_t * restrict seg_cs,
    const uint32_t * restrict seg_cl,
    const uint32_t * restrict fu_s,
    const uint32_t * restrict fu_l,
    double * restrict b1g_pad,
    double * restrict b1sq_p,
    double * restrict rhs_s,
    double * restrict rhs_l
) {
    __m256d ss0 = _mm256_load_pd(seg_sum);
    __m256d ss1 = (r > 4) ? _mm256_load_pd(seg_sum + 4) : _mm256_setzero_pd();
    __m256d ss2 = (r > 8) ? _mm256_load_pd(seg_sum + 8) : _mm256_setzero_pd();
    return rf_stream_3fe_finish_seg_avx2(
        seg_start_c, seg_k, drop_singletons, want_gram, r, r_pad, c0p,
        ss0, ss1, ss2, seg_d, seg_cs, seg_cl, fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l
    );
}

typedef struct {
    RF_ALIGN32 double wsum[2];
    double sum_d[2];
    double sum_d2[2];
    double sum_raw2[2];
    double b1sq[2];
    double g_xx[4];
    double b1_gram[4];
    double ss[2];
    uint32_t dmin_s, dmax_s, dmin_l, dmax_l;
    int have_seg, non_dense0;
    uint64_t seg_fe0, seg_k, seg_start_c, g0, c, first_fe0, last_fe0;
} rf_seg_3fe_r2_state_t;

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_finish_seg_r2_avx2_cold(
    uint64_t seg_start_c,
    uint64_t seg_k,
    int drop_singletons,
    int want_gram,
    const double * restrict c0_in,
    const double * restrict ss_in,
    const double * restrict seg_d2,
    const uint8_t * restrict seg_cs,
    uint32_t * restrict seg_cl,
    const uint32_t * restrict next_cl,
    int n_next,
    const uint32_t * restrict fu_s,
    const uint32_t * restrict fu_l,
    double * restrict b1g_arr,
    double * restrict b1sq_arr,
    double * restrict rhs_s,
    double * restrict rhs_l
) {
    if (RF_UNLIKELY(drop_singletons && seg_k == 1ULL)) return -1;
    __m128d vc0 = _mm_loadu_pd(c0_in);
    __m128d ss = _mm_loadu_pd(ss_in);
    __m128d vb1sq = _mm_loadu_pd(b1sq_arr);
    double inv_k = 1.0 / (double)seg_k;
    __m128d inv_kv = _mm_set1_pd(inv_k);
    __m128d kdv = _mm_set1_pd((double)seg_k);
    __m128d m = _mm_mul_pd(ss, inv_kv);
    __m128d raw = _mm_fmadd_pd(kdv, vc0, ss);
    vb1sq = _mm_fmadd_pd(_mm_mul_pd(inv_kv, raw), raw, vb1sq);
    _mm_storeu_pd(b1sq_arr, vb1sq);
    if (want_gram) {
        double s0 = _mm_cvtsd_f64(ss);
        double s1 = _mm_cvtsd_f64(_mm_unpackhi_pd(ss, ss));
        double m0 = _mm_cvtsd_f64(m);
        double m1 = _mm_cvtsd_f64(_mm_unpackhi_pd(m, m));
        b1g_arr[0] += m0 * s0;
        b1g_arr[1] += m0 * s1;
        b1g_arr[3] += m1 * s1;
    }
    if (seg_k <= 64ULL) {
        int nk = (int)seg_k;
        if (nk == 10) {
            uint64_t cs07;
            memcpy(&cs07, seg_cs, 8);
            if (cs07 == 0x0706050403020100ULL && seg_cs[8] == 8u && seg_cs[9] == 9u) {
                uint32_t cl0 = seg_cl[0];
                __m256i vcl07 = _mm256_loadu_si256((const __m256i *)seg_cl);
                __m256i vexp = _mm256_add_epi32(_mm256_set1_epi32((int)cl0), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vcl07, vexp)) == -1 && seg_cl[8] == cl0 + 8u && seg_cl[9] == cl0 + 9u) {
                    if (n_next > 0) {
                        const double * restrict rl_pf = rhs_l + (size_t)next_cl[0] * 2u;
                        _mm_prefetch((const char *)rl_pf, _MM_HINT_T0);
                        _mm_prefetch((const char *)(rl_pf + 8), _MM_HINT_T0);
                        _mm_prefetch((const char *)(rl_pf + 16), _MM_HINT_T0);
                    }
                    __m256d m4 = _mm256_set_m128d(m, m);
                    __m256d d0 = _mm256_sub_pd(_mm256_load_pd(seg_d2), m4);
                    __m256d d1 = _mm256_sub_pd(_mm256_load_pd(seg_d2 + 4), m4);
                    __m256d d2 = _mm256_sub_pd(_mm256_load_pd(seg_d2 + 8), m4);
                    __m256d d3 = _mm256_sub_pd(_mm256_load_pd(seg_d2 + 12), m4);
                    __m256d d4 = _mm256_sub_pd(_mm256_load_pd(seg_d2 + 16), m4);
                    _mm256_storeu_pd(rhs_s, _mm256_add_pd(_mm256_loadu_pd(rhs_s), d0));
                    _mm256_storeu_pd(rhs_s + 4, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 4), d1));
                    _mm256_storeu_pd(rhs_s + 8, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 8), d2));
                    _mm256_storeu_pd(rhs_s + 12, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 12), d3));
                    _mm256_storeu_pd(rhs_s + 16, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 16), d4));
                    double * restrict rl = rhs_l + (size_t)cl0 * 2u;
                    _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
                    _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), d1));
                    _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), d2));
                    _mm256_storeu_pd(rl + 12, _mm256_add_pd(_mm256_loadu_pd(rl + 12), d3));
                    _mm256_storeu_pd(rl + 16, _mm256_add_pd(_mm256_loadu_pd(rl + 16), d4));
                    return 0;
                }
            }
        }
        for (int pj = 0; pj < 4; pj++) {
            seg_cl[nk + pj] = (pj < n_next) ? next_cl[pj] : 0u;
        }
        for (int p = 0; p < nk; p++) {
            _mm_prefetch((const char *)(rhs_l + (size_t)seg_cl[p + 4] * 2u), _MM_HINT_T0);
            double * restrict rs = rhs_s + (size_t)seg_cs[p] * 2u;
            double * restrict rl = rhs_l + (size_t)seg_cl[p] * 2u;
            __m128d dp = _mm_sub_pd(_mm_load_pd(seg_d2 + (size_t)p * 2u), m);
            _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), dp));
            _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), dp));
        }
    } else {
        for (uint64_t p = seg_start_c; p < seg_start_c + seg_k; p++) {
            double * restrict rs = rhs_s + (size_t)fu_s[p] * 2u;
            double * restrict rl = rhs_l + (size_t)fu_l[p] * 2u;
            _mm_storeu_pd(rs, _mm_sub_pd(_mm_loadu_pd(rs), m));
            _mm_storeu_pd(rl, _mm_sub_pd(_mm_loadu_pd(rl), m));
        }
    }
    return 0;
}

/* Out-of-line FE validation/histogram + fused bmod missingness/in-place centering/stats for r == 2. */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_r2_val_center_avx2(
    int nb, int want_gram, double mv,
    const double * restrict bf0, double fb0, uint32_t * restrict fu0_c,
    const double * restrict bfs, double fb_s, uint32_t span_s, uint32_t * restrict fu_s_c,
    const double * restrict bfl, double fb_l, uint32_t span_l, uint32_t * restrict fu_l_c,
    const double * restrict c0_in,
    double * restrict bmod,
    double * restrict mo_c,
    uint32_t * restrict b_c0, uint32_t * restrict b_cs, uint32_t * restrict b_cl,
    uint32_t * restrict cnt_s, uint32_t * restrict cnt_l,
    rf_seg_3fe_r2_state_t * restrict st
) {
    const __m256d vmv = _mm256_set1_pd(mv);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vfb0 = _mm256_set1_pd(fb0);
    const __m256d vfbs = _mm256_set1_pd(fb_s);
    const __m256d vfbl = _mm256_set1_pd(fb_l);
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0);
    const __m256d vcaps = _mm256_set1_pd((double)span_s);
    const __m256d vcapl = _mm256_set1_pd((double)span_l);
    const __m128i v_ramp4 = _mm_setr_epi32(0, 1, 2, 3);
    const __m128i v_one4 = _mm_set1_epi32(1);
    uint32_t dmin_s = st->dmin_s, dmax_s = st->dmax_s, dmin_l = st->dmin_l, dmax_l = st->dmax_l;
    __m128i vmin_s = _mm_set1_epi32((int)dmin_s), vmax_s = _mm_set1_epi32((int)dmax_s);
    __m128i vmin_l = _mm_set1_epi32((int)dmin_l), vmax_l = _mm_set1_epi32((int)dmax_l);
    __m256d macc = _mm256_setzero_pd();
    int bad = 0;
    int k = 0;
    for (; k + 4 <= nb; k += 4) {
        __m256d v0 = _mm256_load_pd(bf0 + k);
        __m256d vs = _mm256_load_pd(bfs + k);
        __m256d vl = _mm256_load_pd(bfl + k);
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(v0, vmv, _CMP_NLT_UQ));
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(vs, vmv, _CMP_NLT_UQ));
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(vl, vmv, _CMP_NLT_UQ));

        __m256d d0 = _mm256_sub_pd(v0, vfb0);
        __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(d0, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d0, vmax_i32, _CMP_LT_OQ));
        __m128i ci0 = _mm256_cvttpd_epi32(d0);
        ok0 = _mm256_and_pd(ok0, _mm256_cmp_pd(d0, _mm256_cvtepi32_pd(ci0), _CMP_EQ_OQ));

        __m256d ds = _mm256_sub_pd(vs, vfbs);
        __m256d oks = _mm256_and_pd(_mm256_cmp_pd(ds, vzero, _CMP_GE_OQ), _mm256_cmp_pd(ds, vcaps, _CMP_LT_OQ));
        __m128i cis = _mm256_cvttpd_epi32(ds);
        oks = _mm256_and_pd(oks, _mm256_cmp_pd(ds, _mm256_cvtepi32_pd(cis), _CMP_EQ_OQ));

        __m256d dl = _mm256_sub_pd(vl, vfbl);
        __m256d okl = _mm256_and_pd(_mm256_cmp_pd(dl, vzero, _CMP_GE_OQ), _mm256_cmp_pd(dl, vcapl, _CMP_LT_OQ));
        __m128i cil = _mm256_cvttpd_epi32(dl);
        okl = _mm256_and_pd(okl, _mm256_cmp_pd(dl, _mm256_cvtepi32_pd(cil), _CMP_EQ_OQ));

        if (RF_UNLIKELY(_mm256_movemask_pd(_mm256_and_pd(_mm256_and_pd(ok0, oks), okl)) != 0xF)) {
            return 1;
        }
        _mm_store_si128((__m128i *)(b_c0 + k), ci0);
        _mm_store_si128((__m128i *)(b_cs + k), cis);
        _mm_store_si128((__m128i *)(b_cl + k), cil);
        _mm_storeu_si128((__m128i *)(fu0_c + k), ci0);
        _mm_storeu_si128((__m128i *)(fu_s_c + k), cis);
        _mm_storeu_si128((__m128i *)(fu_l_c + k), cil);
        vmin_s = _mm_min_epu32(vmin_s, cis);
        vmax_s = _mm_max_epu32(vmax_s, cis);
        vmin_l = _mm_min_epu32(vmin_l, cil);
        vmax_l = _mm_max_epu32(vmax_l, cil);
        cnt_s[(uint32_t)_mm_cvtsi128_si32(cis)]++;
        cnt_s[(uint32_t)_mm_extract_epi32(cis, 1)]++;
        cnt_s[(uint32_t)_mm_extract_epi32(cis, 2)]++;
        cnt_s[(uint32_t)_mm_extract_epi32(cis, 3)]++;
        uint32_t cl0 = (uint32_t)_mm_cvtsi128_si32(cil);
        if (RF_LIKELY(_mm_movemask_epi8(_mm_cmpeq_epi32(cil, _mm_add_epi32(_mm_set1_epi32((int)cl0), v_ramp4))) == 0xFFFF)) {
            __m128i vc = _mm_loadu_si128((const __m128i *)(cnt_l + cl0));
            _mm_storeu_si128((__m128i *)(cnt_l + cl0), _mm_add_epi32(vc, v_one4));
        } else {
            cnt_l[cl0]++;
            cnt_l[(uint32_t)_mm_extract_epi32(cil, 1)]++;
            cnt_l[(uint32_t)_mm_extract_epi32(cil, 2)]++;
            cnt_l[(uint32_t)_mm_extract_epi32(cil, 3)]++;
        }
    }
    for (; k < nb; k++) {
        double v0 = bf0[k], vs = bfs[k], vl = bfl[k];
        double d0 = v0 - fb0, ds = vs - fb_s, dl = vl - fb_l;
        if (v0 >= mv || vs >= mv || vl >= mv || isnan(v0) || isnan(vs) || isnan(vl)
            || !(d0 >= 0.0 && d0 < 4294967294.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl >= 0.0 && dl < (double)span_l)) {
            return 1;
        }
        uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cli = (uint32_t)dl;
        if ((double)c0i != d0 || (double)csi != ds || (double)cli != dl) return 1;
        b_c0[k] = c0i; b_cs[k] = csi; b_cl[k] = cli;
        fu0_c[k] = c0i; fu_s_c[k] = csi; fu_l_c[k] = cli;
        cnt_s[csi]++; cnt_l[cli]++;
        if (csi < dmin_s) dmin_s = csi;
        if (csi > dmax_s) dmax_s = csi;
        if (cli < dmin_l) dmin_l = cli;
        if (cli > dmax_l) dmax_l = cli;
    }
    {
        uint32_t ts[4], tx[4];
        _mm_storeu_si128((__m128i *)ts, vmin_s);
        _mm_storeu_si128((__m128i *)tx, vmax_s);
        for (int t = 0; t < 4; t++) {
            if (ts[t] < dmin_s) dmin_s = ts[t];
            if (tx[t] > dmax_s) dmax_s = tx[t];
        }
        _mm_storeu_si128((__m128i *)ts, vmin_l);
        _mm_storeu_si128((__m128i *)tx, vmax_l);
        for (int t = 0; t < 4; t++) {
            if (ts[t] < dmin_l) dmin_l = ts[t];
            if (tx[t] > dmax_l) dmax_l = tx[t];
        }
        st->dmin_s = dmin_s; st->dmax_s = dmax_s;
        st->dmin_l = dmin_l; st->dmax_l = dmax_l;
    }

    const __m128d vc0_2 = _mm_loadu_pd(c0_in);
    const __m256d vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
    __m128d vw_2 = _mm_loadu_pd(st->wsum);
    __m128d vd_2 = _mm_loadu_pd(st->sum_d);
    __m128d v2_2 = _mm_loadu_pd(st->sum_d2);
    __m128d vr_2 = _mm_loadu_pd(st->sum_raw2);
    double * restrict zp = bmod;
    if (want_gram) {
        __m256d vw_4 = _mm256_setzero_pd(), vr_4 = _mm256_setzero_pd();
        __m256d vd_4 = _mm256_setzero_pd(), v2_4 = _mm256_setzero_pd(), vg01_4 = _mm256_setzero_pd();
        int i = 0;
        for (; i + 2 <= nb; i += 2, zp += 4) {
            __m256d z = _mm256_load_pd(zp);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z, vmv, _CMP_NLT_UQ));
            vw_4 = _mm256_add_pd(vw_4, z);
            vr_4 = _mm256_fmadd_pd(z, z, vr_4);
            __m256d d = _mm256_sub_pd(z, vc0_4);
            _mm256_store_pd(zp, d);
            vd_4 = _mm256_add_pd(vd_4, d);
            v2_4 = _mm256_fmadd_pd(d, d, v2_4);
            vg01_4 = _mm256_fmadd_pd(d, _mm256_permute_pd(d, 0x5), vg01_4);
        }
        __m128d vgdiag_2 = _mm_set_pd(st->g_xx[3], st->g_xx[0]);
        double g01_2 = st->g_xx[1];
        if (nb >= 2) {
            vw_2 = _mm_add_pd(vw_2, _mm_add_pd(_mm256_castpd256_pd128(vw_4), _mm256_extractf128_pd(vw_4, 1)));
            vr_2 = _mm_add_pd(vr_2, _mm_add_pd(_mm256_castpd256_pd128(vr_4), _mm256_extractf128_pd(vr_4, 1)));
            vd_2 = _mm_add_pd(vd_2, _mm_add_pd(_mm256_castpd256_pd128(vd_4), _mm256_extractf128_pd(vd_4, 1)));
            __m128d f2_2 = _mm_add_pd(_mm256_castpd256_pd128(v2_4), _mm256_extractf128_pd(v2_4, 1));
            v2_2 = _mm_add_pd(v2_2, f2_2);
            vgdiag_2 = _mm_add_pd(vgdiag_2, f2_2);
            g01_2 += _mm_cvtsd_f64(_mm_add_pd(_mm256_castpd256_pd128(vg01_4), _mm256_extractf128_pd(vg01_4, 1)));
        }
        for (; i < nb; i++, zp += 2) {
            bad |= (zp[0] >= mv || isnan(zp[0]) || zp[1] >= mv || isnan(zp[1]));
            __m128d z = _mm_load_pd(zp);
            vw_2 = _mm_add_pd(vw_2, z);
            vr_2 = _mm_fmadd_pd(z, z, vr_2);
            __m128d d = _mm_sub_pd(z, vc0_2);
            _mm_store_pd(zp, d);
            vd_2 = _mm_add_pd(vd_2, d);
            v2_2 = _mm_fmadd_pd(d, d, v2_2);
            vgdiag_2 = _mm_fmadd_pd(d, d, vgdiag_2);
            double d0 = _mm_cvtsd_f64(d);
            double d1 = _mm_cvtsd_f64(_mm_unpackhi_pd(d, d));
            g01_2 += d0 * d1;
        }
        double gd_tmp[2];
        _mm_storeu_pd(gd_tmp, vgdiag_2);
        st->g_xx[0] = gd_tmp[0]; st->g_xx[1] = g01_2; st->g_xx[3] = gd_tmp[1];
    } else {
        double * restrict mo = mo_c;
        __m256d vw_4 = _mm256_setzero_pd(), vr_4 = _mm256_setzero_pd();
        __m256d vd_4 = _mm256_setzero_pd(), v2_4 = _mm256_setzero_pd();
        int i = 0;
        for (; i + 2 <= nb; i += 2, zp += 4, mo += 4) {
            __m256d z = _mm256_load_pd(zp);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z, vmv, _CMP_NLT_UQ));
            vw_4 = _mm256_add_pd(vw_4, z);
            vr_4 = _mm256_fmadd_pd(z, z, vr_4);
            __m256d d = _mm256_sub_pd(z, vc0_4);
            _mm256_store_pd(zp, d);
            _mm256_storeu_pd(mo, d);
            vd_4 = _mm256_add_pd(vd_4, d);
            v2_4 = _mm256_fmadd_pd(d, d, v2_4);
        }
        if (nb >= 2) {
            vw_2 = _mm_add_pd(vw_2, _mm_add_pd(_mm256_castpd256_pd128(vw_4), _mm256_extractf128_pd(vw_4, 1)));
            vr_2 = _mm_add_pd(vr_2, _mm_add_pd(_mm256_castpd256_pd128(vr_4), _mm256_extractf128_pd(vr_4, 1)));
            vd_2 = _mm_add_pd(vd_2, _mm_add_pd(_mm256_castpd256_pd128(vd_4), _mm256_extractf128_pd(vd_4, 1)));
            v2_2 = _mm_add_pd(v2_2, _mm_add_pd(_mm256_castpd256_pd128(v2_4), _mm256_extractf128_pd(v2_4, 1)));
        }
        for (; i < nb; i++, zp += 2, mo += 2) {
            bad |= (zp[0] >= mv || isnan(zp[0]) || zp[1] >= mv || isnan(zp[1]));
            __m128d z = _mm_load_pd(zp);
            vw_2 = _mm_add_pd(vw_2, z);
            vr_2 = _mm_fmadd_pd(z, z, vr_2);
            __m128d d = _mm_sub_pd(z, vc0_2);
            _mm_store_pd(zp, d);
            _mm_storeu_pd(mo, d);
            vd_2 = _mm_add_pd(vd_2, d);
            v2_2 = _mm_fmadd_pd(d, d, v2_2);
        }
    }
    _mm_storeu_pd(st->wsum, vw_2);
    _mm_storeu_pd(st->sum_d, vd_2);
    _mm_storeu_pd(st->sum_d2, v2_2);
    _mm_storeu_pd(st->sum_raw2, vr_2);
    bad |= (_mm256_movemask_pd(macc) != 0);
    return bad ? 1 : 0;
}

/* Out-of-line segment scan for r == 2 with zero-copy balanced-10 fast path & deferred rhs_s. */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_r2_seg_blk_avx2(
    int nb, int drop_singletons, int want_gram,
    const uint32_t * restrict b_c0, const uint32_t * restrict b_cs, uint32_t * restrict b_cl,
    const double * restrict bmod, const double * restrict c0_in,
    const uint32_t * restrict fu_s, const uint32_t * restrict fu_l,
    double * restrict seg_d2, uint8_t * restrict seg_cs, uint32_t * restrict seg_cl,
    double * restrict rhs_s, double * restrict rhs_l,
    rf_seg_3fe_r2_state_t * restrict st
) {
    _mm_storeu_si128((__m128i *)(b_cl + nb), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 4), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 8), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 12), _mm_setzero_si128());

    const __m128d vc0_2 = _mm_loadu_pd(c0_in);
    const __m128d vinv10 = _mm_set1_pd(0.1);
    const __m128d vk10 = _mm_set1_pd(10.0);
    const __m256i vid07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    __m128d vb1sq_2 = _mm_loadu_pd(st->b1sq);
    __m128d ss_2 = _mm_loadu_pd(st->ss);
    double b1g00 = st->b1_gram[0], b1g01 = st->b1_gram[1], b1g11 = st->b1_gram[3];
    int have_seg = st->have_seg, non_dense0 = st->non_dense0;
    uint64_t seg_fe0 = st->seg_fe0, seg_k = st->seg_k, seg_start_c = st->seg_start_c;
    uint64_t g0 = st->g0, c = st->c, first_fe0 = st->first_fe0, last_fe0 = st->last_fe0;

    __m256d vr01 = _mm256_setzero_pd(), vr23 = _mm256_setzero_pd(), vr45 = _mm256_setzero_pd();
    __m256d vr67 = _mm256_setzero_pd(), vr89 = _mm256_setzero_pd();
    __m128d vmean_sub = _mm_setzero_pd();
    int used_vr = 0;

    if (RF_UNLIKELY(!have_seg && nb > 0)) {
        have_seg = 1; first_fe0 = (uint64_t)b_c0[0]; seg_fe0 = first_fe0; seg_start_c = c;
    }

    for (int k = 0; k < nb; ) {
        if (RF_LIKELY(seg_k == 0ULL && k + 10 < nb && (uint64_t)b_c0[k] == seg_fe0 && (uint64_t)b_c0[k + 10] > seg_fe0)) {
            uint32_t c0_32 = (uint32_t)seg_fe0;
            __m256i vt = _mm256_set1_epi32((int)c0_32);
            __m256i v07 = _mm256_loadu_si256((const __m256i *)(b_c0 + k));
            if (RF_LIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi32(v07, vt)) == -1 && b_c0[k + 8] == c0_32 && b_c0[k + 9] == c0_32)) {
                const double * restrict dp = bmod + (size_t)k * 2u;
                __m256d d01 = _mm256_loadu_pd(dp);
                __m256d d23 = _mm256_loadu_pd(dp + 4);
                __m256d d45 = _mm256_loadu_pd(dp + 8);
                __m256d d67 = _mm256_loadu_pd(dp + 12);
                __m256d d89 = _mm256_loadu_pd(dp + 16);
                __m256d sp = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(d01, d23), _mm256_add_pd(d45, d67)), d89);
                __m128d s128 = _mm_add_pd(_mm256_castpd256_pd128(sp), _mm256_extractf128_pd(sp, 1));
                __m128d m = _mm_mul_pd(s128, vinv10);
                __m128d raw = _mm_fmadd_pd(vk10, vc0_2, s128);
                vb1sq_2 = _mm_fmadd_pd(_mm_mul_pd(vinv10, raw), raw, vb1sq_2);
                if (want_gram) {
                    double s0 = _mm_cvtsd_f64(s128);
                    double s1 = _mm_cvtsd_f64(_mm_unpackhi_pd(s128, s128));
                    double m0 = _mm_cvtsd_f64(m);
                    double m1 = _mm_cvtsd_f64(_mm_unpackhi_pd(m, m));
                    b1g00 += m0 * s0;
                    b1g01 += m0 * s1;
                    b1g11 += m1 * s1;
                }
                const uint32_t * restrict cs_p = b_cs + k;
                const uint32_t * restrict cl_p = b_cl + k;
                __m256i vcs07 = _mm256_loadu_si256((const __m256i *)cs_p);
                if (RF_LIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi32(vcs07, vid07)) == -1 && cs_p[8] == 8u && cs_p[9] == 9u)) {
                    vr01 = _mm256_add_pd(vr01, d01);
                    vr23 = _mm256_add_pd(vr23, d23);
                    vr45 = _mm256_add_pd(vr45, d45);
                    vr67 = _mm256_add_pd(vr67, d67);
                    vr89 = _mm256_add_pd(vr89, d89);
                    vmean_sub = _mm_add_pd(vmean_sub, s128);
                    used_vr = 1;
                    uint32_t cl0 = cl_p[0];
                    __m256i vcl07 = _mm256_loadu_si256((const __m256i *)cl_p);
                    __m256i vexp = _mm256_add_epi32(_mm256_set1_epi32((int)cl0), vid07);
                    if (RF_LIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi32(vcl07, vexp)) == -1 && cl_p[8] == cl0 + 8u && cl_p[9] == cl0 + 9u)) {
                        const double * restrict rl_pf = rhs_l + (size_t)cl_p[10] * 2u;
                        _mm_prefetch((const char *)rl_pf, _MM_HINT_T0);
                        _mm_prefetch((const char *)(rl_pf + 8), _MM_HINT_T0);
                        _mm_prefetch((const char *)(rl_pf + 16), _MM_HINT_T0);
                        __m256d m4 = _mm256_set_m128d(m, m);
                        double * restrict rl = rhs_l + (size_t)cl0 * 2u;
                        _mm256_storeu_pd(rl,      _mm256_add_pd(_mm256_loadu_pd(rl),      _mm256_sub_pd(_mm256_loadu_pd(dp),      m4)));
                        _mm256_storeu_pd(rl + 4,  _mm256_add_pd(_mm256_loadu_pd(rl + 4),  _mm256_sub_pd(_mm256_loadu_pd(dp + 4),  m4)));
                        _mm256_storeu_pd(rl + 8,  _mm256_add_pd(_mm256_loadu_pd(rl + 8),  _mm256_sub_pd(_mm256_loadu_pd(dp + 8),  m4)));
                        _mm256_storeu_pd(rl + 12, _mm256_add_pd(_mm256_loadu_pd(rl + 12), _mm256_sub_pd(_mm256_loadu_pd(dp + 12), m4)));
                        _mm256_storeu_pd(rl + 16, _mm256_add_pd(_mm256_loadu_pd(rl + 16), _mm256_sub_pd(_mm256_loadu_pd(dp + 16), m4)));
                    } else {
                        for (int p = 0; p < 10; p++) {
                            _mm_prefetch((const char *)(rhs_l + (size_t)cl_p[p + 16] * 2u), _MM_HINT_T0);
                            double * restrict rl = rhs_l + (size_t)cl_p[p] * 2u;
                            __m128d ep = _mm_sub_pd(_mm_loadu_pd(dp + (size_t)p * 2u), m);
                            _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), ep));
                        }
                    }
                } else {
                    for (int p = 0; p < 10; p++) {
                        _mm_prefetch((const char *)(rhs_l + (size_t)cl_p[p + 16] * 2u), _MM_HINT_T0);
                        double * restrict rs = rhs_s + (size_t)cs_p[p] * 2u;
                        double * restrict rl = rhs_l + (size_t)cl_p[p] * 2u;
                        __m128d ep = _mm_sub_pd(_mm_loadu_pd(dp + (size_t)p * 2u), m);
                        _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), ep));
                        _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), ep));
                    }
                }
                g0++;
                last_fe0 = seg_fe0;
                c += 10ULL;
                k += 10;
                uint64_t next0 = (uint64_t)b_c0[k];
                if (RF_UNLIKELY(next0 > seg_fe0 + 1ULL)) non_dense0 = 1;
                seg_fe0 = next0;
                seg_start_c = c;
                seg_k = 0ULL;
                ss_2 = _mm_setzero_pd();
                continue;
            }
        }
        uint64_t code0 = (uint64_t)b_c0[k];
        uint32_t cs = b_cs[k], cl = b_cl[k];
        if (RF_UNLIKELY(code0 != seg_fe0)) {
            if (RF_UNLIKELY(code0 < seg_fe0)) return 1;
            if (RF_UNLIKELY(code0 > seg_fe0 + 1ULL)) non_dense0 = 1;
            double ss_tmp[2], b1g_tmp[4], b1sq_tmp[2];
            _mm_storeu_pd(ss_tmp, ss_2);
            _mm_storeu_pd(b1sq_tmp, vb1sq_2);
            b1g_tmp[0] = b1g00; b1g_tmp[1] = b1g01; b1g_tmp[3] = b1g11;
            if (RF_UNLIKELY(rf_stream_3fe_finish_seg_r2_avx2_cold(
                seg_start_c, seg_k, drop_singletons, want_gram, c0_in, ss_tmp, seg_d2, seg_cs, seg_cl,
                b_cl + k, nb - k, fu_s, fu_l, b1g_tmp, b1sq_tmp, rhs_s, rhs_l) != 0)) {
                return 1;
            }
            vb1sq_2 = _mm_loadu_pd(b1sq_tmp);
            b1g00 = b1g_tmp[0]; b1g01 = b1g_tmp[1]; b1g11 = b1g_tmp[3];
            g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0ULL;
            ss_2 = _mm_setzero_pd();
            continue;
        }
        last_fe0 = code0;
        __m128d dr = _mm_loadu_pd(bmod + (size_t)k * 2u);
        ss_2 = _mm_add_pd(ss_2, dr);
        if (RF_LIKELY(seg_k < 64ULL)) {
            seg_cs[seg_k] = (uint8_t)cs;
            seg_cl[seg_k] = cl;
            _mm_store_pd(seg_d2 + (size_t)seg_k * 2u, dr);
        } else {
            if (RF_UNLIKELY(seg_k == 64ULL)) {
                for (int p = 0; p < 64; p++) {
                    double * restrict rs = rhs_s + (size_t)seg_cs[p] * 2u;
                    double * restrict rl = rhs_l + (size_t)seg_cl[p] * 2u;
                    __m128d x = _mm_load_pd(seg_d2 + (size_t)p * 2u);
                    _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), x));
                    _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), x));
                }
            }
            double * restrict rs = rhs_s + (size_t)cs * 2u;
            double * restrict rl = rhs_l + (size_t)cl * 2u;
            _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), dr));
            _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), dr));
        }
        seg_k++; c++; k++;
    }

    if (used_vr) {
        __m128d ms = _mm_mul_pd(vmean_sub, vinv10);
        __m256d ms4 = _mm256_set_m128d(ms, ms);
        _mm256_storeu_pd(rhs_s,      _mm256_add_pd(_mm256_loadu_pd(rhs_s),      _mm256_sub_pd(vr01, ms4)));
        _mm256_storeu_pd(rhs_s + 4,  _mm256_add_pd(_mm256_loadu_pd(rhs_s + 4),  _mm256_sub_pd(vr23, ms4)));
        _mm256_storeu_pd(rhs_s + 8,  _mm256_add_pd(_mm256_loadu_pd(rhs_s + 8),  _mm256_sub_pd(vr45, ms4)));
        _mm256_storeu_pd(rhs_s + 12, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 12), _mm256_sub_pd(vr67, ms4)));
        _mm256_storeu_pd(rhs_s + 16, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 16), _mm256_sub_pd(vr89, ms4)));
    }
    _mm_storeu_pd(st->b1sq, vb1sq_2);
    _mm_storeu_pd(st->ss, ss_2);
    st->b1_gram[0] = b1g00; st->b1_gram[1] = b1g01; st->b1_gram[3] = b1g11;
    st->have_seg = have_seg; st->non_dense0 = non_dense0;
    st->seg_fe0 = seg_fe0; st->seg_k = seg_k; st->seg_start_c = seg_start_c;
    st->g0 = g0; st->c = c; st->first_fe0 = first_fe0; st->last_fe0 = last_fe0;
    return 0;
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_ols_3fe_noblock_r2_avx2(
    int o1, int o2,
    int fv0, double fb0, uint32_t *fu0,
    int fv_s, double fb_s, uint32_t span_s, uint32_t *fu_s,
    int fv_l, double fb_l, uint32_t span_l, uint32_t *fu_l,
    const int *bv_in, const double *c0_in, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *non_dense0_out, uint32_t *cnt_s, uint32_t *cnt_l,
    uint32_t *minmax_s, uint32_t *minmax_l,
    double *sum_d, double *sum_d2, double *sum_raw2, double *wsum,
    double *g_xx, double *b1_gram, double *b1sq,
    double *rhs_s, double *rhs_l, double *model_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    const int b0 = bv_in[0], b1 = bv_in[1];
    const int want_gram = (model_out == NULL);

    RF_ALIGN32 double bf0[160], bfs[160], bfl[160], bmod[160 * 2 + 4];
    RF_ALIGN32 uint32_t b_c0[160], b_cs[160], b_cl[180];
    RF_ALIGN32 double seg_d2[64 * 2];
    RF_ALIGN32 uint8_t seg_cs[64];
    RF_ALIGN32 uint32_t seg_cl[68];

    rf_seg_3fe_r2_state_t st;
    memset(&st, 0, sizeof(st));
    st.wsum[0] = wsum[0]; st.wsum[1] = wsum[1];
    st.sum_d[0] = sum_d[0]; st.sum_d[1] = sum_d[1];
    st.sum_d2[0] = sum_d2[0]; st.sum_d2[1] = sum_d2[1];
    st.sum_raw2[0] = sum_raw2[0]; st.sum_raw2[1] = sum_raw2[1];
    st.b1sq[0] = b1sq[0]; st.b1sq[1] = b1sq[1];
    if (want_gram) {
        st.g_xx[0] = g_xx[0]; st.g_xx[1] = g_xx[1]; st.g_xx[3] = g_xx[3];
        st.b1_gram[0] = b1_gram[0]; st.b1_gram[1] = b1_gram[1]; st.b1_gram[3] = b1_gram[3];
    }
    st.dmin_s = span_s; st.dmax_s = 0u; st.dmin_l = span_l; st.dmax_l = 0u;

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 160) ? 160 : rem;
        ST_retcode err_rc = 0;
        {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_s, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_l, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(b0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(b1, o, &tmp); if (rc) return -(int)rc;
            }
            return -198;
        }
        if (RF_UNLIKELY(rf_stream_3fe_r2_val_center_avx2(
            nb, want_gram, mv,
            bf0, fb0, fu0 + st.c,
            bfs, fb_s, span_s, fu_s + st.c,
            bfl, fb_l, span_l, fu_l + st.c,
            c0_in, bmod, want_gram ? NULL : (model_out + (size_t)st.c * 2u),
            b_c0, b_cs, b_cl, cnt_s, cnt_l, &st) != 0)) {
            *fault_out = 1; return 0;
        }
        if (RF_UNLIKELY(rf_stream_3fe_r2_seg_blk_avx2(
            nb, drop_singletons, want_gram,
            b_c0, b_cs, b_cl, bmod, c0_in,
            fu_s, fu_l, seg_d2, seg_cs, seg_cl,
            rhs_s, rhs_l, &st) != 0)) {
            *fault_out = 1; return 0;
        }
        o_base += nb;
    }
    if (st.have_seg && st.seg_k > 0ULL) {
        if (RF_UNLIKELY(rf_stream_3fe_finish_seg_r2_avx2_cold(
            st.seg_start_c, st.seg_k, drop_singletons, want_gram, c0_in, st.ss, seg_d2, seg_cs, seg_cl,
            NULL, 0, fu_s, fu_l, st.b1_gram, st.b1sq, rhs_s, rhs_l) != 0)) {
            *fault_out = 1; return 0;
        }
        st.g0++;
    }
    wsum[0] = st.wsum[0]; wsum[1] = st.wsum[1];
    sum_d[0] = st.sum_d[0]; sum_d[1] = st.sum_d[1];
    sum_d2[0] = st.sum_d2[0]; sum_d2[1] = st.sum_d2[1];
    sum_raw2[0] = st.sum_raw2[0]; sum_raw2[1] = st.sum_raw2[1];
    b1sq[0] = st.b1sq[0]; b1sq[1] = st.b1sq[1];
    if (want_gram) {
        g_xx[0] = st.g_xx[0]; g_xx[1] = st.g_xx[1]; g_xx[3] = st.g_xx[3];
        b1_gram[0] = st.b1_gram[0]; b1_gram[1] = st.b1_gram[1]; b1_gram[3] = st.b1_gram[3];
    }
    minmax_s[0] = st.dmin_s; minmax_s[1] = st.dmax_s;
    minmax_l[0] = st.dmin_l; minmax_l[1] = st.dmax_l;
    *n_obs_out = st.c; *g0_out = st.g0; *first_fe0_out = st.first_fe0;
    *last_fe0_out = st.last_fe0; *non_dense0_out = st.non_dense0;
    return 0;
}

/* Out-of-line centering + missing-check + block stats for r >= 4 (0 YMM spills on r == 11,
 * and frees 12+ YMM registers in rf_stream_ols_3fe_noblock_avx2 across SF_vdata & finish_seg). */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_center_stats_block_avx2(
    const double * restrict bmod,
    int nb,
    int r,
    const double * restrict c0p,
    double mv,
    double * restrict gd_buf,
    double * restrict w_p,
    double * restrict r2_p,
    double * restrict d_p,
    double * restrict d2_p
) {
    const __m256d vmv = _mm256_set1_pd(mv);
    __m256d macc = _mm256_setzero_pd();
    const double * restrict zp = bmod;
    double * restrict dp = gd_buf;
    if (r <= 4) {
        __m256d vc0 = _mm256_load_pd(c0p);
        __m256d vr0 = _mm256_load_pd(r2_p);
        __m256d vd0 = _mm256_setzero_pd();
        __m256d v20 = _mm256_load_pd(d2_p);
        for (int k = 0; k < nb; k++, zp += r, dp += 12) {
            __m256d z0 = _mm256_loadu_pd(zp);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z0, vmv, _CMP_NLT_UQ));
            vr0 = _mm256_fmadd_pd(z0, z0, vr0);
            __m256d d0 = _mm256_sub_pd(z0, vc0);
            vd0 = _mm256_add_pd(vd0, d0);
            v20 = _mm256_fmadd_pd(d0, d0, v20);
            _mm256_store_pd(dp, d0);
        }
        const __m256d vnb = _mm256_set1_pd((double)nb);
        _mm256_store_pd(w_p, _mm256_add_pd(_mm256_load_pd(w_p), _mm256_fmadd_pd(vnb, vc0, vd0)));
        _mm256_store_pd(r2_p, vr0);
        _mm256_store_pd(d_p, _mm256_add_pd(_mm256_load_pd(d_p), vd0));
        _mm256_store_pd(d2_p, v20);
    } else if (r <= 8) {
        const __m256d mask1 = _mm256_castsi256_pd(_mm256_setr_epi64x(
            -1LL, (r > 5) ? -1LL : 0LL, (r > 6) ? -1LL : 0LL, (r > 7) ? -1LL : 0LL));
        __m256d vc0 = _mm256_load_pd(c0p), vc1 = _mm256_load_pd(c0p + 4);
        __m256d vr0 = _mm256_load_pd(r2_p), vr1 = _mm256_load_pd(r2_p + 4);
        __m256d vd0 = _mm256_setzero_pd(), vd1 = _mm256_setzero_pd();
        __m256d v20 = _mm256_load_pd(d2_p), v21 = _mm256_load_pd(d2_p + 4);
        for (int k = 0; k < nb; k++, zp += r, dp += 12) {
            __m256d z0 = _mm256_loadu_pd(zp);
            __m256d z1 = _mm256_and_pd(_mm256_loadu_pd(zp + 4), mask1);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z0, vmv, _CMP_NLT_UQ));
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z1, vmv, _CMP_NLT_UQ));
            vr0 = _mm256_fmadd_pd(z0, z0, vr0); vr1 = _mm256_fmadd_pd(z1, z1, vr1);
            __m256d d0 = _mm256_sub_pd(z0, vc0);
            __m256d d1 = _mm256_and_pd(_mm256_sub_pd(z1, vc1), mask1);
            vd0 = _mm256_add_pd(vd0, d0); vd1 = _mm256_add_pd(vd1, d1);
            v20 = _mm256_fmadd_pd(d0, d0, v20); v21 = _mm256_fmadd_pd(d1, d1, v21);
            _mm256_store_pd(dp, d0);
            _mm256_store_pd(dp + 4, d1);
        }
        const __m256d vnb = _mm256_set1_pd((double)nb);
        _mm256_store_pd(w_p, _mm256_add_pd(_mm256_load_pd(w_p), _mm256_fmadd_pd(vnb, vc0, vd0)));
        _mm256_store_pd(w_p + 4, _mm256_add_pd(_mm256_load_pd(w_p + 4), _mm256_and_pd(_mm256_fmadd_pd(vnb, vc1, vd1), mask1)));
        _mm256_store_pd(r2_p, vr0); _mm256_store_pd(r2_p + 4, vr1);
        _mm256_store_pd(d_p, _mm256_add_pd(_mm256_load_pd(d_p), vd0));
        _mm256_store_pd(d_p + 4, _mm256_add_pd(_mm256_load_pd(d_p + 4), vd1));
        _mm256_store_pd(d2_p, v20); _mm256_store_pd(d2_p + 4, v21);
    } else {
        const __m256d mask2 = _mm256_castsi256_pd(_mm256_setr_epi64x(
            -1LL, (r > 9) ? -1LL : 0LL, (r > 10) ? -1LL : 0LL, (r > 11) ? -1LL : 0LL));
        __m256d vr0 = _mm256_load_pd(r2_p), vr1 = _mm256_load_pd(r2_p + 4), vr2 = _mm256_load_pd(r2_p + 8);
        __m256d vd0 = _mm256_setzero_pd(), vd1 = _mm256_setzero_pd(), vd2 = _mm256_setzero_pd();
        __m256d v20 = _mm256_load_pd(d2_p), v21 = _mm256_load_pd(d2_p + 4), v22 = _mm256_load_pd(d2_p + 8);
        for (int k = 0; k < nb; k++, zp += r, dp += 12) {
            __m256d z0 = _mm256_loadu_pd(zp);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z0, vmv, _CMP_NLT_UQ));
            vr0 = _mm256_fmadd_pd(z0, z0, vr0);
            __m256d d0 = _mm256_sub_pd(z0, _mm256_load_pd(c0p));
            vd0 = _mm256_add_pd(vd0, d0);
            v20 = _mm256_fmadd_pd(d0, d0, v20);
            _mm256_store_pd(dp, d0);

            __m256d z1 = _mm256_loadu_pd(zp + 4);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z1, vmv, _CMP_NLT_UQ));
            vr1 = _mm256_fmadd_pd(z1, z1, vr1);
            __m256d d1 = _mm256_sub_pd(z1, _mm256_load_pd(c0p + 4));
            vd1 = _mm256_add_pd(vd1, d1);
            v21 = _mm256_fmadd_pd(d1, d1, v21);
            _mm256_store_pd(dp + 4, d1);

            __m256d z2 = _mm256_and_pd(_mm256_loadu_pd(zp + 8), mask2);
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(z2, vmv, _CMP_NLT_UQ));
            vr2 = _mm256_fmadd_pd(z2, z2, vr2);
            __m256d d2 = _mm256_and_pd(_mm256_sub_pd(z2, _mm256_load_pd(c0p + 8)), mask2);
            vd2 = _mm256_add_pd(vd2, d2);
            v22 = _mm256_fmadd_pd(d2, d2, v22);
            _mm256_store_pd(dp + 8, d2);
        }
        const __m256d vnb = _mm256_set1_pd((double)nb);
        _mm256_store_pd(w_p, _mm256_add_pd(_mm256_load_pd(w_p), _mm256_fmadd_pd(vnb, _mm256_load_pd(c0p), vd0)));
        _mm256_store_pd(w_p + 4, _mm256_add_pd(_mm256_load_pd(w_p + 4), _mm256_fmadd_pd(vnb, _mm256_load_pd(c0p + 4), vd1)));
        _mm256_store_pd(w_p + 8, _mm256_add_pd(_mm256_load_pd(w_p + 8), _mm256_and_pd(_mm256_fmadd_pd(vnb, _mm256_load_pd(c0p + 8), vd2), mask2)));
        _mm256_store_pd(r2_p, vr0); _mm256_store_pd(r2_p + 4, vr1); _mm256_store_pd(r2_p + 8, vr2);
        _mm256_store_pd(d_p, _mm256_add_pd(_mm256_load_pd(d_p), vd0));
        _mm256_store_pd(d_p + 4, _mm256_add_pd(_mm256_load_pd(d_p + 4), vd1));
        _mm256_store_pd(d_p + 8, _mm256_add_pd(_mm256_load_pd(d_p + 8), vd2));
        _mm256_store_pd(d2_p, v20); _mm256_store_pd(d2_p + 4, v21); _mm256_store_pd(d2_p + 8, v22);
    }
    return _mm256_movemask_pd(macc) != 0;
}

/* Out-of-line AVX2 FE decode + histogram + min/max for 64-row block (0 live YMMs across SF_vdata). */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_decode_fe_hist_avx2(
    int nb, int r, double mv,
    const double * restrict bf0, double fb0, uint32_t * restrict fu0,
    const double * restrict bfs, double fb_s, uint32_t span_s, uint32_t * restrict fu_s,
    const double * restrict bfl, double fb_l, uint32_t span_l, uint32_t * restrict fu_l,
    const double * restrict bmod, uint64_t c,
    uint32_t * restrict b_c0, uint32_t * restrict b_cs, uint32_t * restrict b_cl,
    uint32_t * restrict cnt_s, uint32_t * restrict cnt_l,
    uint32_t *dmin_s_io, uint32_t *dmax_s_io, uint32_t *dmin_l_io, uint32_t *dmax_l_io
) {
    const __m256d vmv = _mm256_set1_pd(mv);
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vfb0 = _mm256_set1_pd(fb0);
    const __m256d vfbs = _mm256_set1_pd(fb_s);
    const __m256d vfbl = _mm256_set1_pd(fb_l);
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0);
    const __m256d vcaps = _mm256_set1_pd((double)span_s);
    const __m256d vcapl = _mm256_set1_pd((double)span_l);
    uint32_t dmin_s = *dmin_s_io, dmax_s = *dmax_s_io, dmin_l = *dmin_l_io, dmax_l = *dmax_l_io;
    __m128i vmin_s = _mm_set1_epi32((int)dmin_s), vmax_s = _mm_set1_epi32((int)dmax_s);
    __m128i vmin_l = _mm_set1_epi32((int)dmin_l), vmax_l = _mm_set1_epi32((int)dmax_l);
    int bad = 0, k = 0;
    /* When `fb + cap < mv`, the ordered range comparisons `0 <= d < cap` already reject both
     * `NaN` and Stata missing values (`>= mv`), eliminating 6 AVX2 ops/iter and freeing 2 YMMs
     * so `vmin_s`/`vmax_s` stay register-resident. */
    const int fast_mv = (fb0 + 2147483647.0 < mv) && (fb_s + (double)span_s < mv) && (fb_l + (double)span_l < mv);
    if (RF_LIKELY(fast_mv)) {
        __m256d ok_all = _mm256_castsi256_pd(_mm256_set1_epi64x(-1LL));
        for (; k + 4 <= nb; k += 4) {
            __m256d d0 = _mm256_sub_pd(_mm256_load_pd(&bf0[k]), vfb0);
            __m128i ci0 = _mm256_cvttpd_epi32(d0);
            __m256d ok0 = _mm256_and_pd(
                _mm256_and_pd(_mm256_cmp_pd(d0, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d0, vmax_i32, _CMP_LT_OQ)),
                _mm256_cmp_pd(d0, _mm256_cvtepi32_pd(ci0), _CMP_EQ_OQ));

            __m256d ds = _mm256_sub_pd(_mm256_load_pd(&bfs[k]), vfbs);
            __m128i cis = _mm256_cvttpd_epi32(ds);
            __m256d oks = _mm256_and_pd(
                _mm256_and_pd(_mm256_cmp_pd(ds, vzero, _CMP_GE_OQ), _mm256_cmp_pd(ds, vcaps, _CMP_LT_OQ)),
                _mm256_cmp_pd(ds, _mm256_cvtepi32_pd(cis), _CMP_EQ_OQ));

            __m256d dl = _mm256_sub_pd(_mm256_load_pd(&bfl[k]), vfbl);
            __m128i cil = _mm256_cvttpd_epi32(dl);
            __m256d okl = _mm256_and_pd(
                _mm256_and_pd(_mm256_cmp_pd(dl, vzero, _CMP_GE_OQ), _mm256_cmp_pd(dl, vcapl, _CMP_LT_OQ)),
                _mm256_cmp_pd(dl, _mm256_cvtepi32_pd(cil), _CMP_EQ_OQ));

            ok_all = _mm256_and_pd(ok_all, _mm256_and_pd(_mm256_and_pd(ok0, oks), okl));
            _mm_store_si128((__m128i *)(b_c0 + k), ci0);
            _mm_store_si128((__m128i *)(b_cs + k), cis);
            _mm_store_si128((__m128i *)(b_cl + k), cil);
            _mm_storeu_si128((__m128i *)(fu0 + c + k), ci0);
            _mm_storeu_si128((__m128i *)(fu_s + c + k), cis);
            _mm_storeu_si128((__m128i *)(fu_l + c + k), cil);
            vmin_s = _mm_min_epu32(vmin_s, cis);
            vmax_s = _mm_max_epu32(vmax_s, cis);
            vmin_l = _mm_min_epu32(vmin_l, cil);
            vmax_l = _mm_max_epu32(vmax_l, cil);
        }
        if (RF_UNLIKELY(_mm256_movemask_pd(ok_all) != 0xF)) return 1;
    } else {
        __m256d macc_fe = vzero;
        for (; k + 4 <= nb; k += 4) {
            __m256d v0 = _mm256_load_pd(&bf0[k]);
            __m256d vs = _mm256_load_pd(&bfs[k]);
            __m256d vl = _mm256_load_pd(&bfl[k]);
            macc_fe = _mm256_or_pd(macc_fe, _mm256_cmp_pd(v0, vmv, _CMP_NLT_UQ));
            macc_fe = _mm256_or_pd(macc_fe, _mm256_cmp_pd(vs, vmv, _CMP_NLT_UQ));
            macc_fe = _mm256_or_pd(macc_fe, _mm256_cmp_pd(vl, vmv, _CMP_NLT_UQ));

            __m256d d0 = _mm256_sub_pd(v0, vfb0);
            __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(d0, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d0, vmax_i32, _CMP_LT_OQ));
            __m128i ci0 = _mm256_cvttpd_epi32(d0);
            ok0 = _mm256_and_pd(ok0, _mm256_cmp_pd(d0, _mm256_cvtepi32_pd(ci0), _CMP_EQ_OQ));

            __m256d ds = _mm256_sub_pd(vs, vfbs);
            __m256d oks = _mm256_and_pd(_mm256_cmp_pd(ds, vzero, _CMP_GE_OQ), _mm256_cmp_pd(ds, vcaps, _CMP_LT_OQ));
            __m128i cis = _mm256_cvttpd_epi32(ds);
            oks = _mm256_and_pd(oks, _mm256_cmp_pd(ds, _mm256_cvtepi32_pd(cis), _CMP_EQ_OQ));

            __m256d dl = _mm256_sub_pd(vl, vfbl);
            __m256d okl = _mm256_and_pd(_mm256_cmp_pd(dl, vzero, _CMP_GE_OQ), _mm256_cmp_pd(dl, vcapl, _CMP_LT_OQ));
            __m128i cil = _mm256_cvttpd_epi32(dl);
            okl = _mm256_and_pd(okl, _mm256_cmp_pd(dl, _mm256_cvtepi32_pd(cil), _CMP_EQ_OQ));

            if (RF_UNLIKELY(_mm256_movemask_pd(_mm256_and_pd(_mm256_and_pd(ok0, oks), okl)) != 0xF)) {
                return 1;
            }
            _mm_store_si128((__m128i *)(b_c0 + k), ci0);
            _mm_store_si128((__m128i *)(b_cs + k), cis);
            _mm_store_si128((__m128i *)(b_cl + k), cil);
            _mm_storeu_si128((__m128i *)(fu0 + c + k), ci0);
            _mm_storeu_si128((__m128i *)(fu_s + c + k), cis);
            _mm_storeu_si128((__m128i *)(fu_l + c + k), cil);
            vmin_s = _mm_min_epu32(vmin_s, cis);
            vmax_s = _mm_max_epu32(vmax_s, cis);
            vmin_l = _mm_min_epu32(vmin_l, cil);
            vmax_l = _mm_max_epu32(vmax_l, cil);
        }
        if (RF_UNLIKELY(_mm256_movemask_pd(macc_fe) != 0)) return 1;
    }
    for (; k < nb; k++) {
        double v0 = bf0[k], vs = bfs[k], vl = bfl[k];
        double d0 = v0 - fb0, ds = vs - fb_s, dl = vl - fb_l;
        if (v0 >= mv || vs >= mv || vl >= mv || isnan(v0) || isnan(vs) || isnan(vl)
            || !(d0 >= 0.0 && d0 < 4294967294.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl >= 0.0 && dl < (double)span_l)) {
            return 1;
        }
        uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cli = (uint32_t)dl;
        if ((double)c0i != d0 || (double)csi != ds || (double)cli != dl) return 1;
        b_c0[k] = c0i; b_cs[k] = csi; b_cl[k] = cli;
        fu0[c + k] = c0i; fu_s[c + k] = csi; fu_l[c + k] = cli;
        if (csi < dmin_s) dmin_s = csi;
        if (csi > dmax_s) dmax_s = csi;
        if (cli < dmin_l) dmin_l = cli;
        if (cli > dmax_l) dmax_l = cli;
    }
    if (r < 4) {
        int tot_dbl = nb * r, i = 0;
        __m256d macc = vzero, macc1 = vzero, macc2 = vzero, macc3 = vzero;
        for (; i + 16 <= tot_dbl; i += 16) {
            macc  = _mm256_or_pd(macc,  _mm256_cmp_pd(_mm256_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ));
            macc1 = _mm256_or_pd(macc1, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i + 4), vmv, _CMP_NLT_UQ));
            macc2 = _mm256_or_pd(macc2, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i + 8), vmv, _CMP_NLT_UQ));
            macc3 = _mm256_or_pd(macc3, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i + 12), vmv, _CMP_NLT_UQ));
        }
        macc = _mm256_or_pd(_mm256_or_pd(macc, macc1), _mm256_or_pd(macc2, macc3));
        for (; i + 4 <= tot_dbl; i += 4) {
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ));
        }
        for (; i < tot_dbl; i++) bad |= (bmod[i] >= mv || isnan(bmod[i]));
        if (RF_UNLIKELY(bad || (_mm256_movemask_pd(macc) != 0))) return 1;
    }

    /* Reduce block min/max once per 64-row block. */
    {
        __m128i t1 = _mm_min_epu32(vmin_s, _mm_shuffle_epi32(vmin_s, 0x4E));
        t1 = _mm_min_epu32(t1, _mm_shuffle_epi32(t1, 0xB1));
        uint32_t mn_s = (uint32_t)_mm_cvtsi128_si32(t1);
        __m128i t2 = _mm_max_epu32(vmax_s, _mm_shuffle_epi32(vmax_s, 0x4E));
        t2 = _mm_max_epu32(t2, _mm_shuffle_epi32(t2, 0xB1));
        uint32_t mx_s = (uint32_t)_mm_cvtsi128_si32(t2);
        __m128i t3 = _mm_min_epu32(vmin_l, _mm_shuffle_epi32(vmin_l, 0x4E));
        t3 = _mm_min_epu32(t3, _mm_shuffle_epi32(t3, 0xB1));
        uint32_t mn_l = (uint32_t)_mm_cvtsi128_si32(t3);
        __m128i t4 = _mm_max_epu32(vmax_l, _mm_shuffle_epi32(vmax_l, 0x4E));
        t4 = _mm_max_epu32(t4, _mm_shuffle_epi32(t4, 0xB1));
        uint32_t mx_l = (uint32_t)_mm_cvtsi128_si32(t4);
        if (mn_s < dmin_s) dmin_s = mn_s;
        if (mx_s > dmax_s) dmax_s = mx_s;
        if (mn_l < dmin_l) dmin_l = mn_l;
        if (mx_l > dmax_l) dmax_l = mx_l;
        *dmin_s_io = dmin_s; *dmax_s_io = dmax_s;
        *dmin_l_io = dmin_l; *dmax_l_io = dmax_l;
    }

    if (span_l <= 65536u) {
        int hk = 0;
        for (; hk + 4 <= nb; hk += 4) {
            cnt_s[b_cs[hk]]++;     cnt_l[b_cl[hk]]++;
            cnt_s[b_cs[hk + 1]]++; cnt_l[b_cl[hk + 1]]++;
            cnt_s[b_cs[hk + 2]]++; cnt_l[b_cl[hk + 2]]++;
            cnt_s[b_cs[hk + 3]]++; cnt_l[b_cl[hk + 3]]++;
        }
        for (; hk < nb; hk++) {
            cnt_s[b_cs[hk]]++;
            cnt_l[b_cl[hk]]++;
        }
    } else {
        int hk = 0;
        for (; hk + 16 < nb; hk++) {
            _mm_prefetch((const char *)&cnt_l[b_cl[hk + 16]], _MM_HINT_T0);
            cnt_s[b_cs[hk]]++;
            cnt_l[b_cl[hk]]++;
        }
        for (; hk < nb; hk++) {
            cnt_s[b_cs[hk]]++;
            cnt_l[b_cl[hk]]++;
        }
    }
    return 0;
}

typedef struct {
    int have_seg;
    int non_dense0;
    int seg_blk_start;
    uint64_t seg_fe0;
    uint64_t seg_k;
    uint64_t seg_start_c;
    uint64_t g0;
    uint64_t c;
    uint64_t first_fe0;
    uint64_t last_fe0;
    RF_ALIGN32 double ss[12];
} rf_seg_3fe_state_t;

/* Out-of-line specialized segment pass for r == 11, want_gram == 1 (0 spills across SF_vdata,
 * zero runtime r/want_gram branches, balanced-10 full-segment fast path). */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_seg_r11_gram_avx2(
    int nb, int drop_singletons,
    const uint32_t * restrict b_c0, const uint32_t * restrict b_cs, uint32_t * restrict b_cl,
    const double * restrict gd_buf, const double * restrict c0p,
    const uint32_t * restrict fu_s, const uint32_t * restrict fu_l,
    double * restrict seg_d, uint32_t * restrict seg_cs32, uint32_t * restrict seg_cl,
    double * restrict b1g_pad, double * restrict b1g_id10_pad, double * restrict b1sq_p,
    double * restrict rhs_s, double * restrict rhs_l,
    double * restrict seg_s, int * restrict n_id10_io,
    rf_seg_3fe_state_t * restrict st
) {
    _mm_storeu_si128((__m128i *)(b_cl + nb), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 4), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 8), _mm_setzero_si128());
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vinv10 = _mm256_set1_pd(0.1);
    const __m256d vk10 = _mm256_set1_pd(10.0);
    const __m256d vc0k_0 = _mm256_mul_pd(vk10, _mm256_load_pd(c0p));
    const __m256d vc0k_1 = _mm256_mul_pd(vk10, _mm256_load_pd(c0p + 4));
    const __m256d vc0k_2 = _mm256_mul_pd(vk10, _mm256_load_pd(c0p + 8));
    __m256d b1q0 = _mm256_load_pd(b1sq_p);
    __m256d b1q1 = _mm256_load_pd(b1sq_p + 4);
    __m256d b1q2 = _mm256_load_pd(b1sq_p + 8);
    __m256d ss0 = _mm256_load_pd(st->ss);
    __m256d ss1 = _mm256_load_pd(st->ss + 4);
    __m256d ss2 = _mm256_load_pd(st->ss + 8);
    int n_id10 = *n_id10_io;
    int have_seg = st->have_seg, non_dense0 = st->non_dense0, seg_blk_start = st->seg_blk_start;
    uint64_t seg_fe0 = st->seg_fe0, seg_k = st->seg_k, seg_start_c = st->seg_start_c;
    uint64_t g0 = st->g0, c = st->c, first_fe0 = st->first_fe0, last_fe0 = st->last_fe0;

    for (int k = 0; k < nb; ) {
        if (RF_LIKELY(have_seg && seg_k == 0ULL && k + 10 < nb && (uint64_t)b_c0[k] == seg_fe0 && (uint64_t)b_c0[k + 10] > seg_fe0)) {
            uint32_t c0_32 = (uint32_t)seg_fe0;
            __m256i vt = _mm256_set1_epi32((int)c0_32);
            __m256i v07 = _mm256_loadu_si256((const __m256i *)(b_c0 + k));
            if (RF_LIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi32(v07, vt)) == -1 && b_c0[k + 8] == c0_32 && b_c0[k + 9] == c0_32)) {
                const double * restrict dp0 = gd_buf + (size_t)k * 12u;
                __m256d a0 = _mm256_add_pd(_mm256_load_pd(dp0 + 0 * 12), _mm256_load_pd(dp0 + 2 * 12));
                __m256d b0 = _mm256_add_pd(_mm256_load_pd(dp0 + 1 * 12), _mm256_load_pd(dp0 + 3 * 12));
                a0 = _mm256_add_pd(a0, _mm256_add_pd(_mm256_load_pd(dp0 + 4 * 12), _mm256_load_pd(dp0 + 6 * 12)));
                b0 = _mm256_add_pd(b0, _mm256_add_pd(_mm256_load_pd(dp0 + 5 * 12), _mm256_load_pd(dp0 + 7 * 12)));
                a0 = _mm256_add_pd(a0, _mm256_load_pd(dp0 + 8 * 12));
                b0 = _mm256_add_pd(b0, _mm256_load_pd(dp0 + 9 * 12));
                __m256d s0 = _mm256_add_pd(a0, b0);

                __m256d a1 = _mm256_add_pd(_mm256_load_pd(dp0 + 0 * 12 + 4), _mm256_load_pd(dp0 + 2 * 12 + 4));
                __m256d b1 = _mm256_add_pd(_mm256_load_pd(dp0 + 1 * 12 + 4), _mm256_load_pd(dp0 + 3 * 12 + 4));
                a1 = _mm256_add_pd(a1, _mm256_add_pd(_mm256_load_pd(dp0 + 4 * 12 + 4), _mm256_load_pd(dp0 + 6 * 12 + 4)));
                b1 = _mm256_add_pd(b1, _mm256_add_pd(_mm256_load_pd(dp0 + 5 * 12 + 4), _mm256_load_pd(dp0 + 7 * 12 + 4)));
                a1 = _mm256_add_pd(a1, _mm256_load_pd(dp0 + 8 * 12 + 4));
                b1 = _mm256_add_pd(b1, _mm256_load_pd(dp0 + 9 * 12 + 4));
                __m256d s1 = _mm256_add_pd(a1, b1);

                __m256d a2 = _mm256_add_pd(_mm256_load_pd(dp0 + 0 * 12 + 8), _mm256_load_pd(dp0 + 2 * 12 + 8));
                __m256d b2 = _mm256_add_pd(_mm256_load_pd(dp0 + 1 * 12 + 8), _mm256_load_pd(dp0 + 3 * 12 + 8));
                a2 = _mm256_add_pd(a2, _mm256_add_pd(_mm256_load_pd(dp0 + 4 * 12 + 8), _mm256_load_pd(dp0 + 6 * 12 + 8)));
                b2 = _mm256_add_pd(b2, _mm256_add_pd(_mm256_load_pd(dp0 + 5 * 12 + 8), _mm256_load_pd(dp0 + 7 * 12 + 8)));
                a2 = _mm256_add_pd(a2, _mm256_load_pd(dp0 + 8 * 12 + 8));
                b2 = _mm256_add_pd(b2, _mm256_load_pd(dp0 + 9 * 12 + 8));
                __m256d s2 = _mm256_add_pd(a2, b2);

                __m256d m0 = _mm256_mul_pd(s0, vinv10);
                __m256d m1 = _mm256_mul_pd(s1, vinv10);
                __m256d m2 = _mm256_mul_pd(s2, vinv10);
                __m256d r0v = _mm256_add_pd(vc0k_0, s0);
                __m256d r1v = _mm256_add_pd(vc0k_1, s1);
                __m256d r2v = _mm256_add_pd(vc0k_2, s2);
                b1q0 = _mm256_fmadd_pd(_mm256_mul_pd(vinv10, r0v), r0v, b1q0);
                b1q1 = _mm256_fmadd_pd(_mm256_mul_pd(vinv10, r1v), r1v, b1q1);
                b1q2 = _mm256_fmadd_pd(_mm256_mul_pd(vinv10, r2v), r2v, b1q2);
                /* Batch segment sums across blocks for register-blocked SYRK (amortizes 11x11 load/store). */
                double * restrict ss_dst = seg_s + (size_t)n_id10 * 12u;
                _mm256_store_pd(ss_dst, s0);
                _mm256_store_pd(ss_dst + 4, s1);
                _mm256_store_pd(ss_dst + 8, s2);
                n_id10++;
                const uint32_t * restrict cs_p = b_cs + k;
                const uint32_t * restrict cl_p = b_cl + k;
                for (int p = 0; p < 10; p++) {
                    const double * restrict rl_pf = rhs_l + (size_t)cl_p[p + 12] * 12u;
                    _mm_prefetch((const char *)rl_pf, _MM_HINT_T0);
                    _mm_prefetch((const char *)(rl_pf + 8), _MM_HINT_T0);
                    double * restrict rs = rhs_s + (size_t)cs_p[p] * 12u;
                    double * restrict rl = rhs_l + (size_t)cl_p[p] * 12u;
                    const double * restrict dp = dp0 + (size_t)p * 12u;
                    __m256d d0 = _mm256_sub_pd(_mm256_load_pd(dp), m0);
                    __m256d d1 = _mm256_sub_pd(_mm256_load_pd(dp + 4), m1);
                    __m256d d2 = _mm256_sub_pd(_mm256_load_pd(dp + 8), m2);
                    _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), d0));
                    _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), d1));
                    _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), d2));
                    _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
                    _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), d1));
                    _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), d2));
                }
                g0++;
                last_fe0 = seg_fe0;
                c += 10ULL;
                k += 10;
                uint64_t next0 = (uint64_t)b_c0[k];
                if (RF_UNLIKELY(next0 > seg_fe0 + 1ULL)) non_dense0 = 1;
                seg_fe0 = next0;
                seg_start_c = c;
                seg_k = 0ULL;
                seg_blk_start = k;
                ss0 = vzero; ss1 = vzero; ss2 = vzero;
                continue;
            }
        }
        uint64_t code0 = (uint64_t)b_c0[k];
        if (RF_UNLIKELY(!have_seg)) {
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_start_c = c; seg_k = 0ULL; seg_blk_start = k;
            continue;
        } else if (RF_UNLIKELY(code0 < seg_fe0)) {
            return 1;
        } else if (code0 > seg_fe0) {
            if (RF_UNLIKELY(code0 > seg_fe0 + 1ULL)) non_dense0 = 1;
            const double *d_src;
            const uint32_t *cs_src;
            const uint32_t *cl_src;
            if (RF_LIKELY(seg_blk_start >= 0)) {
                d_src = gd_buf + (size_t)seg_blk_start * 12u;
                cs_src = b_cs + seg_blk_start;
                cl_src = b_cl + seg_blk_start;
            } else {
                if (seg_k <= 100ULL) {
                    int nk = (int)seg_k;
                    int rem_n = nb - k;
                    for (int pj = 0; pj < 8; pj++) seg_cl[nk + pj] = (pj < rem_n) ? b_cl[k + pj] : 0u;
                }
                d_src = seg_d; cs_src = seg_cs32; cl_src = seg_cl;
            }
            _mm256_store_pd(b1sq_p, b1q0);
            _mm256_store_pd(b1sq_p + 4, b1q1);
            _mm256_store_pd(b1sq_p + 8, b1q2);
            _mm256_store_pd(st->ss, ss0);
            _mm256_store_pd(st->ss + 4, ss1);
            _mm256_store_pd(st->ss + 8, ss2);
            if (RF_UNLIKELY(rf_stream_3fe_finish_seg_avx2_cold(
                seg_start_c, seg_k, drop_singletons, 1, 11, 12, c0p,
                st->ss, d_src, cs_src, cl_src,
                fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l) != 0)) {
                return 1;
            }
            b1q0 = _mm256_load_pd(b1sq_p);
            b1q1 = _mm256_load_pd(b1sq_p + 4);
            b1q2 = _mm256_load_pd(b1sq_p + 8);
            g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0ULL; seg_blk_start = k;
            ss0 = vzero; ss1 = vzero; ss2 = vzero;
            continue;
        }
        last_fe0 = code0;
        const double * restrict d_row = gd_buf + (size_t)k * 12u;
        __m256d dr0 = _mm256_load_pd(d_row);
        __m256d dr1 = _mm256_load_pd(d_row + 4);
        __m256d dr2 = _mm256_load_pd(d_row + 8);
        ss0 = _mm256_add_pd(ss0, dr0);
        ss1 = _mm256_add_pd(ss1, dr1);
        ss2 = _mm256_add_pd(ss2, dr2);
        if (RF_UNLIKELY(seg_blk_start < 0)) {
            uint32_t cs = b_cs[k], cl = b_cl[k];
            if (seg_k < 100ULL) {
                seg_cs32[seg_k] = cs; seg_cl[seg_k] = cl;
                double * restrict sd = seg_d + (size_t)seg_k * 12u;
                _mm256_store_pd(sd, dr0);
                _mm256_store_pd(sd + 4, dr1);
                _mm256_store_pd(sd + 8, dr2);
            } else {
                if (RF_UNLIKELY(seg_k == 100ULL)) {
                    for (int p = 0; p < 100; p++) {
                        double * restrict rs = rhs_s + (size_t)seg_cs32[p] * 12u;
                        double * restrict rl = rhs_l + (size_t)seg_cl[p] * 12u;
                        const double * restrict ddp = seg_d + (size_t)p * 12u;
                        __m256d x0 = _mm256_load_pd(ddp), x1 = _mm256_load_pd(ddp + 4), x2 = _mm256_load_pd(ddp + 8);
                        _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), x0));
                        _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), x0));
                        _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), x1));
                        _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), x1));
                        _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), x2));
                        _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), x2));
                    }
                }
                double * restrict rs = rhs_s + (size_t)cs * 12u;
                double * restrict rl = rhs_l + (size_t)cl * 12u;
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), dr0));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), dr0));
                _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), dr1));
                _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), dr1));
                _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), dr2));
                _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), dr2));
            }
        }
        seg_k++; c++; k++;
    }
    if (n_id10 >= 116) {
        rf_syrk_gd_buf(seg_s, n_id10, 11, b1g_id10_pad);
        n_id10 = 0;
    }
    *n_id10_io = n_id10;
    _mm256_store_pd(b1sq_p, b1q0);
    _mm256_store_pd(b1sq_p + 4, b1q1);
    _mm256_store_pd(b1sq_p + 8, b1q2);
    if (have_seg && seg_blk_start >= 0) {
        int nk = (int)seg_k;
        for (int p = 0; p < nk; p++) {
            seg_cs32[p] = b_cs[seg_blk_start + p];
            seg_cl[p] = b_cl[seg_blk_start + p];
            const double * restrict sp_d = gd_buf + (size_t)(seg_blk_start + p) * 12u;
            double * restrict dp_d = seg_d + (size_t)p * 12u;
            _mm256_store_pd(dp_d, _mm256_load_pd(sp_d));
            _mm256_store_pd(dp_d + 4, _mm256_load_pd(sp_d + 4));
            _mm256_store_pd(dp_d + 8, _mm256_load_pd(sp_d + 8));
        }
        seg_blk_start = -1;
    }
    _mm256_store_pd(st->ss, ss0);
    _mm256_store_pd(st->ss + 4, ss1);
    _mm256_store_pd(st->ss + 8, ss2);
    st->have_seg = have_seg; st->non_dense0 = non_dense0; st->seg_blk_start = seg_blk_start;
    st->seg_fe0 = seg_fe0; st->seg_k = seg_k; st->seg_start_c = seg_start_c;
    st->g0 = g0; st->c = c; st->first_fe0 = first_fe0; st->last_fe0 = last_fe0;
    return 0;
}

/* Out-of-line specialized segment pass for r == 6, want_gram == 0 (0 spills across SF_vdata,
 * zero runtime r/want_gram branches, balanced-10 full-segment fast path). */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_seg_r6_nogram_avx2(
    int nb, int drop_singletons,
    const uint32_t * restrict b_c0, const uint32_t * restrict b_cs, uint32_t * restrict b_cl,
    const double * restrict gd_buf, const double * restrict c0p,
    const uint32_t * restrict fu_s, const uint32_t * restrict fu_l,
    double * restrict seg_d, uint32_t * restrict seg_cs32, uint32_t * restrict seg_cl,
    double * restrict b1g_pad, double * restrict b1sq_p,
    double * restrict rhs_s, double * restrict rhs_l,
    rf_seg_3fe_state_t * restrict st
) {
    _mm_storeu_si128((__m128i *)(b_cl + nb), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 4), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 8), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 12), _mm_setzero_si128());
    const __m256d vzero = _mm256_setzero_pd();
    const __m256d vinv10 = _mm256_set1_pd(0.1);
    const __m256d vk10 = _mm256_set1_pd(10.0);
    const __m256d vc0k_0 = _mm256_mul_pd(vk10, _mm256_load_pd(c0p));
    const __m256d vc0k_1 = _mm256_mul_pd(vk10, _mm256_load_pd(c0p + 4));
    __m256d b1q0 = _mm256_load_pd(b1sq_p);
    __m256d b1q1 = _mm256_load_pd(b1sq_p + 4);
    __m256d ss0 = _mm256_load_pd(st->ss);
    __m256d ss1 = _mm256_load_pd(st->ss + 4);
    int have_seg = st->have_seg, non_dense0 = st->non_dense0, seg_blk_start = st->seg_blk_start;
    uint64_t seg_fe0 = st->seg_fe0, seg_k = st->seg_k, seg_start_c = st->seg_start_c;
    uint64_t g0 = st->g0, c = st->c, first_fe0 = st->first_fe0, last_fe0 = st->last_fe0;

    for (int k = 0; k < nb; ) {
        if (RF_LIKELY(have_seg && seg_k == 0ULL && k + 10 < nb && (uint64_t)b_c0[k] == seg_fe0 && (uint64_t)b_c0[k + 10] > seg_fe0)) {
            uint32_t c0_32 = (uint32_t)seg_fe0;
            __m256i vt = _mm256_set1_epi32((int)c0_32);
            __m256i v07 = _mm256_loadu_si256((const __m256i *)(b_c0 + k));
            if (RF_LIKELY(_mm256_movemask_epi8(_mm256_cmpeq_epi32(v07, vt)) == -1 && b_c0[k + 8] == c0_32 && b_c0[k + 9] == c0_32)) {
                const double * restrict dp0 = gd_buf + (size_t)k * 12u;
                __m256d a0 = _mm256_add_pd(_mm256_load_pd(dp0 + 0 * 12), _mm256_load_pd(dp0 + 2 * 12));
                __m256d b0 = _mm256_add_pd(_mm256_load_pd(dp0 + 1 * 12), _mm256_load_pd(dp0 + 3 * 12));
                a0 = _mm256_add_pd(a0, _mm256_add_pd(_mm256_load_pd(dp0 + 4 * 12), _mm256_load_pd(dp0 + 6 * 12)));
                b0 = _mm256_add_pd(b0, _mm256_add_pd(_mm256_load_pd(dp0 + 5 * 12), _mm256_load_pd(dp0 + 7 * 12)));
                a0 = _mm256_add_pd(a0, _mm256_load_pd(dp0 + 8 * 12));
                b0 = _mm256_add_pd(b0, _mm256_load_pd(dp0 + 9 * 12));
                __m256d s0 = _mm256_add_pd(a0, b0);

                __m256d a1 = _mm256_add_pd(_mm256_load_pd(dp0 + 0 * 12 + 4), _mm256_load_pd(dp0 + 2 * 12 + 4));
                __m256d b1 = _mm256_add_pd(_mm256_load_pd(dp0 + 1 * 12 + 4), _mm256_load_pd(dp0 + 3 * 12 + 4));
                a1 = _mm256_add_pd(a1, _mm256_add_pd(_mm256_load_pd(dp0 + 4 * 12 + 4), _mm256_load_pd(dp0 + 6 * 12 + 4)));
                b1 = _mm256_add_pd(b1, _mm256_add_pd(_mm256_load_pd(dp0 + 5 * 12 + 4), _mm256_load_pd(dp0 + 7 * 12 + 4)));
                a1 = _mm256_add_pd(a1, _mm256_load_pd(dp0 + 8 * 12 + 4));
                b1 = _mm256_add_pd(b1, _mm256_load_pd(dp0 + 9 * 12 + 4));
                __m256d s1 = _mm256_add_pd(a1, b1);

                __m256d m0 = _mm256_mul_pd(s0, vinv10);
                __m256d m1 = _mm256_mul_pd(s1, vinv10);
                __m256d r0v = _mm256_add_pd(vc0k_0, s0);
                __m256d r1v = _mm256_add_pd(vc0k_1, s1);
                b1q0 = _mm256_fmadd_pd(_mm256_mul_pd(vinv10, r0v), r0v, b1q0);
                b1q1 = _mm256_fmadd_pd(_mm256_mul_pd(vinv10, r1v), r1v, b1q1);

                const uint32_t * restrict cs_p = b_cs + k;
                const uint32_t * restrict cl_p = b_cl + k;
                for (int p = 0; p < 10; p++) {
                    _mm_prefetch((const char *)(rhs_l + (size_t)cl_p[p + 16] * 8u), _MM_HINT_T0);
                    double * restrict rs = rhs_s + (size_t)cs_p[p] * 8u;
                    double * restrict rl = rhs_l + (size_t)cl_p[p] * 8u;
                    const double * restrict dp = dp0 + (size_t)p * 12u;
                    __m256d d0 = _mm256_sub_pd(_mm256_load_pd(dp), m0);
                    __m256d d1 = _mm256_sub_pd(_mm256_load_pd(dp + 4), m1);
                    _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), d0));
                    _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), d1));
                    _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
                    _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), d1));
                }
                g0++;
                last_fe0 = seg_fe0;
                c += 10ULL;
                k += 10;
                uint64_t next0 = (uint64_t)b_c0[k];
                if (RF_UNLIKELY(next0 > seg_fe0 + 1ULL)) non_dense0 = 1;
                seg_fe0 = next0;
                seg_start_c = c;
                seg_k = 0ULL;
                seg_blk_start = k;
                ss0 = vzero; ss1 = vzero;
                continue;
            }
        }
        uint64_t code0 = (uint64_t)b_c0[k];
        if (RF_UNLIKELY(!have_seg)) {
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_start_c = c; seg_k = 0ULL; seg_blk_start = k;
            continue;
        } else if (RF_UNLIKELY(code0 < seg_fe0)) {
            return 1;
        } else if (code0 > seg_fe0) {
            if (RF_UNLIKELY(code0 > seg_fe0 + 1ULL)) non_dense0 = 1;
            const double *d_src;
            const uint32_t *cs_src;
            const uint32_t *cl_src;
            if (RF_LIKELY(seg_blk_start >= 0)) {
                d_src = gd_buf + (size_t)seg_blk_start * 12u;
                cs_src = b_cs + seg_blk_start;
                cl_src = b_cl + seg_blk_start;
            } else {
                if (seg_k <= 100ULL) {
                    int nk = (int)seg_k;
                    int rem_n = nb - k;
                    for (int pj = 0; pj < 8; pj++) seg_cl[nk + pj] = (pj < rem_n) ? b_cl[k + pj] : 0u;
                }
                d_src = seg_d; cs_src = seg_cs32; cl_src = seg_cl;
            }
            _mm256_store_pd(b1sq_p, b1q0);
            _mm256_store_pd(b1sq_p + 4, b1q1);
            _mm256_store_pd(st->ss, ss0);
            _mm256_store_pd(st->ss + 4, ss1);
            if (RF_UNLIKELY(rf_stream_3fe_finish_seg_avx2_cold(
                seg_start_c, seg_k, drop_singletons, 0, 6, 8, c0p,
                st->ss, d_src, cs_src, cl_src,
                fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l) != 0)) {
                return 1;
            }
            b1q0 = _mm256_load_pd(b1sq_p);
            b1q1 = _mm256_load_pd(b1sq_p + 4);
            g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0ULL; seg_blk_start = k;
            ss0 = vzero; ss1 = vzero;
            continue;
        }
        last_fe0 = code0;
        const double * restrict d_row = gd_buf + (size_t)k * 12u;
        __m256d dr0 = _mm256_load_pd(d_row);
        __m256d dr1 = _mm256_load_pd(d_row + 4);
        ss0 = _mm256_add_pd(ss0, dr0);
        ss1 = _mm256_add_pd(ss1, dr1);
        if (RF_UNLIKELY(seg_blk_start < 0)) {
            uint32_t cs = b_cs[k], cl = b_cl[k];
            if (seg_k < 100ULL) {
                seg_cs32[seg_k] = cs; seg_cl[seg_k] = cl;
                double * restrict sd = seg_d + (size_t)seg_k * 12u;
                _mm256_store_pd(sd, dr0);
                _mm256_store_pd(sd + 4, dr1);
            } else {
                if (RF_UNLIKELY(seg_k == 100ULL)) {
                    for (int p = 0; p < 100; p++) {
                        double * restrict rs = rhs_s + (size_t)seg_cs32[p] * 8u;
                        double * restrict rl = rhs_l + (size_t)seg_cl[p] * 8u;
                        const double * restrict ddp = seg_d + (size_t)p * 12u;
                        __m256d x0 = _mm256_load_pd(ddp), x1 = _mm256_load_pd(ddp + 4);
                        _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), x0));
                        _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), x0));
                        _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), x1));
                        _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), x1));
                    }
                }
                double * restrict rs = rhs_s + (size_t)cs * 8u;
                double * restrict rl = rhs_l + (size_t)cl * 8u;
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), dr0));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), dr0));
                _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), dr1));
                _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), dr1));
            }
        }
        seg_k++; c++; k++;
    }
    if (have_seg && seg_blk_start >= 0) {
        int nk = (int)seg_k;
        for (int p = 0; p < nk; p++) {
            seg_cs32[p] = b_cs[seg_blk_start + p];
            seg_cl[p] = b_cl[seg_blk_start + p];
            const double * restrict sp_d = gd_buf + (size_t)(seg_blk_start + p) * 12u;
            double * restrict dp_d = seg_d + (size_t)p * 12u;
            _mm256_store_pd(dp_d, _mm256_load_pd(sp_d));
            _mm256_store_pd(dp_d + 4, _mm256_load_pd(sp_d + 4));
        }
        seg_blk_start = -1;
    }
    _mm256_store_pd(b1sq_p, b1q0);
    _mm256_store_pd(b1sq_p + 4, b1q1);
    _mm256_store_pd(st->ss, ss0);
    _mm256_store_pd(st->ss + 4, ss1);
    st->have_seg = have_seg; st->non_dense0 = non_dense0; st->seg_blk_start = seg_blk_start;
    st->seg_fe0 = seg_fe0; st->seg_k = seg_k; st->seg_start_c = seg_start_c;
    st->g0 = g0; st->c = c; st->first_fe0 = first_fe0; st->last_fe0 = last_fe0;
    return 0;
}

/* Out-of-line generic segment pass for r >= 4 (keeps rf_stream_ols_3fe_noblock_avx2 spill-free). */
static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_3fe_seg_generic_avx2(
    int nb, int r, int r_pad, int want_gram, int drop_singletons,
    const uint32_t * restrict b_c0, const uint32_t * restrict b_cs, uint32_t * restrict b_cl,
    const double * restrict gd_buf, const double * restrict c0p,
    const uint32_t * restrict fu_s, const uint32_t * restrict fu_l,
    double * restrict seg_d, uint32_t * restrict seg_cs32, uint32_t * restrict seg_cl,
    double * restrict b1g_pad, double * restrict b1sq_p,
    double * restrict rhs_s, double * restrict rhs_l,
    rf_seg_3fe_state_t * restrict st
) {
    _mm_storeu_si128((__m128i *)(b_cl + nb), _mm_setzero_si128());
    _mm_storeu_si128((__m128i *)(b_cl + nb + 4), _mm_setzero_si128());
    const __m256d vzero = _mm256_setzero_pd();
    __m256d ss0 = _mm256_load_pd(st->ss);
    __m256d ss1 = (r > 4) ? _mm256_load_pd(st->ss + 4) : vzero;
    __m256d ss2 = (r > 8) ? _mm256_load_pd(st->ss + 8) : vzero;
    int have_seg = st->have_seg, non_dense0 = st->non_dense0, seg_blk_start = st->seg_blk_start;
    uint64_t seg_fe0 = st->seg_fe0, seg_k = st->seg_k, seg_start_c = st->seg_start_c;
    uint64_t g0 = st->g0, c = st->c, first_fe0 = st->first_fe0, last_fe0 = st->last_fe0;

    for (int k = 0; k < nb; k++) {
        uint64_t code0 = (uint64_t)b_c0[k];
        if (!have_seg) {
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_start_c = c; seg_blk_start = k;
        } else if (RF_UNLIKELY(code0 < seg_fe0)) {
            return 1;
        } else if (code0 > seg_fe0) {
            if (RF_UNLIKELY(code0 > seg_fe0 + 1ULL)) non_dense0 = 1;
            const double *d_src;
            const uint32_t *cs_src;
            const uint32_t *cl_src;
            if (RF_LIKELY(seg_blk_start >= 0)) {
                d_src = gd_buf + (size_t)seg_blk_start * 12u;
                cs_src = b_cs + seg_blk_start;
                cl_src = b_cl + seg_blk_start;
            } else {
                if (seg_k <= 100ULL) {
                    int nk = (int)seg_k;
                    int rem_n = nb - k;
                    for (int pj = 0; pj < 8; pj++) seg_cl[nk + pj] = (pj < rem_n) ? b_cl[k + pj] : 0u;
                }
                d_src = seg_d; cs_src = seg_cs32; cl_src = seg_cl;
            }
            _mm256_store_pd(st->ss, ss0);
            if (r > 4) _mm256_store_pd(st->ss + 4, ss1);
            if (r > 8) _mm256_store_pd(st->ss + 8, ss2);
            if (RF_UNLIKELY(rf_stream_3fe_finish_seg_avx2_cold(
                seg_start_c, seg_k, drop_singletons, want_gram, r, r_pad, c0p,
                st->ss, d_src, cs_src, cl_src,
                fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l) != 0)) {
                return 1;
            }
            g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0; seg_blk_start = k;
            ss0 = vzero; ss1 = vzero; ss2 = vzero;
        }
        last_fe0 = code0;
        const double * restrict d_row = gd_buf + (size_t)k * 12u;
        __m256d dr0 = _mm256_load_pd(d_row);
        ss0 = _mm256_add_pd(ss0, dr0);
        __m256d dr1 = vzero, dr2 = vzero;
        if (r > 4) { dr1 = _mm256_load_pd(d_row + 4); ss1 = _mm256_add_pd(ss1, dr1); }
        if (r > 8) { dr2 = _mm256_load_pd(d_row + 8); ss2 = _mm256_add_pd(ss2, dr2); }
        if (RF_UNLIKELY(seg_blk_start < 0)) {
            uint32_t cs = b_cs[k], cl = b_cl[k];
            if (seg_k < 100ULL) {
                seg_cs32[seg_k] = cs; seg_cl[seg_k] = cl;
                double * restrict sd = seg_d + (size_t)seg_k * 12u;
                _mm256_store_pd(sd, dr0);
                if (r > 4) _mm256_store_pd(sd + 4, dr1);
                if (r > 8) _mm256_store_pd(sd + 8, dr2);
            } else {
                if (RF_UNLIKELY(seg_k == 100ULL)) {
                    for (int p = 0; p < 100; p++) {
                        double * restrict rs = rhs_s + (size_t)seg_cs32[p] * (size_t)r_pad;
                        double * restrict rl = rhs_l + (size_t)seg_cl[p] * (size_t)r_pad;
                        const double * restrict ddp = seg_d + (size_t)p * 12u;
                        __m256d x0 = _mm256_load_pd(ddp);
                        _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), x0));
                        _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), x0));
                        if (r > 4) {
                            __m256d x1 = _mm256_load_pd(ddp + 4);
                            _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), x1));
                            _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), x1));
                        }
                        if (r > 8) {
                            __m256d x2 = _mm256_load_pd(ddp + 8);
                            _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), x2));
                            _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), x2));
                        }
                    }
                }
                double * restrict rs = rhs_s + (size_t)cs * (size_t)r_pad;
                double * restrict rl = rhs_l + (size_t)cl * (size_t)r_pad;
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), dr0));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), dr0));
                if (r > 4) {
                    _mm256_storeu_pd(rs + 4, _mm256_add_pd(_mm256_loadu_pd(rs + 4), dr1));
                    _mm256_storeu_pd(rl + 4, _mm256_add_pd(_mm256_loadu_pd(rl + 4), dr1));
                }
                if (r > 8) {
                    _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), dr2));
                    _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), dr2));
                }
            }
        }
        seg_k++; c++;
    }
    if (have_seg && seg_blk_start >= 0) {
        int nk = (int)seg_k;
        for (int p = 0; p < nk; p++) {
            seg_cs32[p] = b_cs[seg_blk_start + p];
            seg_cl[p] = b_cl[seg_blk_start + p];
            const double * restrict sp_d = gd_buf + (size_t)(seg_blk_start + p) * 12u;
            double * restrict dp_d = seg_d + (size_t)p * 12u;
            _mm256_store_pd(dp_d, _mm256_load_pd(sp_d));
            if (r > 4) _mm256_store_pd(dp_d + 4, _mm256_load_pd(sp_d + 4));
            if (r > 8) _mm256_store_pd(dp_d + 8, _mm256_load_pd(sp_d + 8));
        }
        seg_blk_start = -1;
    }
    _mm256_store_pd(st->ss, ss0);
    if (r > 4) _mm256_store_pd(st->ss + 4, ss1);
    if (r > 8) _mm256_store_pd(st->ss + 8, ss2);
    st->have_seg = have_seg; st->non_dense0 = non_dense0; st->seg_blk_start = seg_blk_start;
    st->seg_fe0 = seg_fe0; st->seg_k = seg_k; st->seg_start_c = seg_start_c;
    st->g0 = g0; st->c = c; st->first_fe0 = first_fe0; st->last_fe0 = last_fe0;
    return 0;
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) void rf_stream_3fe_write_model_avx2(
    const double * restrict gd_buf, double * restrict mo, int nb, int r, int use_nt_model
) {
    const double * restrict sp = gd_buf;
    if (r == 6) {
        int k = 0;
        if (RF_LIKELY(use_nt_model && (((uintptr_t)mo & 15u) == 0u))) {
            while ((((uintptr_t)mo & 63u) != 0u) && k < nb) {
                _mm256_storeu_pd(mo, _mm256_load_pd(sp));
                _mm_storeu_pd(mo + 4, _mm_load_pd(sp + 4));
                sp += 12; mo += 6; k++;
            }
            for (; k + 4 <= nb; k += 4, sp += 48, mo += 24) {
                __m256d a0v = _mm256_load_pd(sp);
                __m128d a1v = _mm_load_pd(sp + 4);
                __m128d b0v = _mm_load_pd(sp + 12);
                __m256d b1v = _mm256_loadu_pd(sp + 14);
                __m256d c0v = _mm256_load_pd(sp + 24);
                __m128d c1v = _mm_load_pd(sp + 28);
                __m128d d0v = _mm_load_pd(sp + 36);
                __m256d d1v = _mm256_loadu_pd(sp + 38);
                __m256d m1v = _mm256_insertf128_pd(_mm256_castpd128_pd256(a1v), b0v, 1);
                __m256d m4v = _mm256_insertf128_pd(_mm256_castpd128_pd256(c1v), d0v, 1);
                _mm256_stream_pd(mo, a0v);
                _mm256_stream_pd(mo + 4, m1v);
                _mm256_stream_pd(mo + 8, b1v);
                _mm256_stream_pd(mo + 12, c0v);
                _mm256_stream_pd(mo + 16, m4v);
                _mm256_stream_pd(mo + 20, d1v);
            }
        }
        for (; k < nb; k++, sp += 12, mo += 6) {
            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
            _mm_storeu_pd(mo + 4, _mm_load_pd(sp + 4));
        }
    } else if (r == 11) {
        for (int k = 0; k < nb; k++, sp += 12, mo += 11) {
            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
            _mm256_storeu_pd(mo + 4, _mm256_load_pd(sp + 4));
            _mm_storeu_pd(mo + 8, _mm_load_pd(sp + 8));
            mo[10] = sp[10];
        }
    } else if (r == 4) {
        for (int k = 0; k < nb; k++, sp += 12, mo += 4) {
            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
        }
    } else if (r == 8) {
        for (int k = 0; k < nb; k++, sp += 12, mo += 8) {
            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
            _mm256_storeu_pd(mo + 4, _mm256_load_pd(sp + 4));
        }
    } else {
        for (int k = 0; k < nb; k++, sp += 12, mo += r) {
            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
            if (r > 8) _mm256_storeu_pd(mo + 4, _mm256_load_pd(sp + 4));
            for (int j = (r > 8) ? 8 : 4; j < r; j++) mo[j] = sp[j];
        }
    }
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_stream_ols_3fe_noblock_avx2(
    int o1, int o2,
    int fv0, double fb0, uint32_t *fu0,
    int fv_s, double fb_s, uint32_t span_s, uint32_t *fu_s,
    int fv_l, double fb_l, uint32_t span_l, uint32_t *fu_l,
    const int *bv_in, int r, const double *c0_in, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *non_dense0_out, uint32_t *cnt_s, uint32_t *cnt_l,
    uint32_t *minmax_s, uint32_t *minmax_l,
    double *sum_d, double *sum_d2, double *sum_raw2, double *wsum,
    double *g_xx, double *b1_gram, double *b1sq,
    double *rhs_s, double *rhs_l, double *model_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int bv[12];
    RF_ALIGN32 double c0p[12], w_p[12], d_p[12], d2_p[12], r2_p[12], b1sq_p[12];
    RF_ALIGN32 double gxx_pad[12 * 12], b1g_pad[12 * 12], b1g_id10_pad[12 * 12], seg_sum[12];
    memset(c0p, 0, sizeof(c0p)); memset(w_p, 0, sizeof(w_p));
    memset(d_p, 0, sizeof(d_p)); memset(d2_p, 0, sizeof(d2_p));
    memset(r2_p, 0, sizeof(r2_p)); memset(b1sq_p, 0, sizeof(b1sq_p));
    memset(gxx_pad, 0, sizeof(gxx_pad)); memset(b1g_pad, 0, sizeof(b1g_pad));
    memset(b1g_id10_pad, 0, sizeof(b1g_id10_pad)); memset(seg_sum, 0, sizeof(seg_sum));
    for (int j = 0; j < r; j++) {
        bv[j] = bv_in[j]; c0p[j] = c0_in[j];
        w_p[j] = wsum[j]; d_p[j] = sum_d[j];
        d2_p[j] = sum_d2[j]; r2_p[j] = sum_raw2[j];
        b1sq_p[j] = b1sq[j];
    }
    const int r_pad = (r < 4) ? r : (r <= 4) ? 4 : (r <= 8) ? 8 : 12;
    const int want_gram = (model_out == NULL);
    if (want_gram) {
        for (int a = 0; a < r; a++) {
            for (int b = a; b < r; b++) {
                gxx_pad[a * 12 + b] = g_xx[a * r + b];
                b1g_pad[a * 12 + b] = b1_gram[a * r + b];
            }
        }
    }

    RF_ALIGN32 double bf0[100], bfs[100], bfl[100], bmod[100 * 12 + 12];
    RF_ALIGN32 uint32_t b_c0[100], b_cs[100], b_cl[120];
    RF_ALIGN32 double gd_buf[100 * 12];
    RF_ALIGN32 double seg_d[100 * 12];
    RF_ALIGN32 double seg_s_id10[128 * 12];
    int n_id10_buf = 0;
    uint8_t seg_cs[100];
    uint32_t seg_cs32[100];
    uint32_t seg_cl[108];
    const int use_nt_model = (model_out != NULL) && ((o2 - o1) >= 262144);

    uint32_t dmin_s = span_s, dmax_s = 0u, dmin_l = span_l, dmax_l = 0u;
    rf_seg_3fe_state_t st;
    memset(&st, 0, sizeof(st));
    st.seg_blk_start = -1;

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 100) ? 100 : rem;
        ST_retcode err_rc = 0;
        if (r == 11) {
            const int b0 = bv[0], b1 = bv[1], b2 = bv[2], b3 = bv[3], b4 = bv[4];
            const int b5 = bv[5], b6 = bv[6], b7 = bv[7], b8 = bv[8], b9 = bv[9], b10 = bv[10];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 11) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(b2, o, &rp[2]);
                err_rc |= vdata(b3, o, &rp[3]);
                err_rc |= vdata(b4, o, &rp[4]);
                err_rc |= vdata(b5, o, &rp[5]);
                err_rc |= vdata(b6, o, &rp[6]);
                err_rc |= vdata(b7, o, &rp[7]);
                err_rc |= vdata(b8, o, &rp[8]);
                err_rc |= vdata(b9, o, &rp[9]);
                err_rc |= vdata(b10, o, &rp[10]);
            }
        } else if (r == 6) {
            const int b0 = bv[0], b1 = bv[1], b2 = bv[2], b3 = bv[3], b4 = bv[4], b5 = bv[5];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 6) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(b2, o, &rp[2]);
                err_rc |= vdata(b3, o, &rp[3]);
                err_rc |= vdata(b4, o, &rp[4]);
                err_rc |= vdata(b5, o, &rp[5]);
            }
        } else if (r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            if (use_nt_model) _mm_sfence();
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_s, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_l, o, &tmp); if (rc) return -(int)rc;
                for (int j = 0; j < r; j++) { rc = vdata(bv[j], o, &tmp); if (rc) return -(int)rc; }
            }
            return -198;
        }
        if (RF_UNLIKELY(rf_stream_3fe_decode_fe_hist_avx2(
                nb, r, mv, bf0, fb0, fu0, bfs, fb_s, span_s, fu_s, bfl, fb_l, span_l, fu_l,
                bmod, st.c, b_c0, b_cs, b_cl, cnt_s, cnt_l,
                &dmin_s, &dmax_s, &dmin_l, &dmax_l) != 0)) {
            if (use_nt_model) _mm_sfence();
            *fault_out = 1; return 0;
        }

        if (r >= 4) {
            memset(bmod + (size_t)nb * (size_t)r, 0, 12u * sizeof(double));
            if (RF_UNLIKELY(rf_center_stats_block_avx2(bmod, nb, r, c0p, mv, gd_buf, w_p, r2_p, d_p, d2_p))) {
                if (use_nt_model) _mm_sfence();
                *fault_out = 1; return 0;
            }
            if (want_gram) {
                rf_syrk_gd_buf(gd_buf, nb, r, gxx_pad);
            } else {
                rf_stream_3fe_write_model_avx2(gd_buf, model_out + (size_t)st.c * (size_t)r, nb, r, use_nt_model);
            }

            int seg_fault;
            if (r == 11 && want_gram) {
                seg_fault = rf_stream_3fe_seg_r11_gram_avx2(
                    nb, drop_singletons, b_c0, b_cs, b_cl, gd_buf, c0p,
                    fu_s, fu_l, seg_d, seg_cs32, seg_cl, b1g_pad, b1g_id10_pad, b1sq_p, rhs_s, rhs_l, seg_s_id10, &n_id10_buf, &st);
            } else if (r == 6 && !want_gram) {
                seg_fault = rf_stream_3fe_seg_r6_nogram_avx2(
                    nb, drop_singletons, b_c0, b_cs, b_cl, gd_buf, c0p,
                    fu_s, fu_l, seg_d, seg_cs32, seg_cl, b1g_pad, b1sq_p, rhs_s, rhs_l, &st);
            } else {
                seg_fault = rf_stream_3fe_seg_generic_avx2(
                    nb, r, r_pad, want_gram, drop_singletons, b_c0, b_cs, b_cl, gd_buf, c0p,
                    fu_s, fu_l, seg_d, seg_cs32, seg_cl, b1g_pad, b1sq_p, rhs_s, rhs_l, &st);
            }
            if (RF_UNLIKELY(seg_fault != 0)) {
                if (use_nt_model) _mm_sfence();
                *fault_out = 1; return 0;
            }
        } else {
            for (int k = 0; k < nb; k++) {
                uint64_t code0 = (uint64_t)b_c0[k];
                uint32_t cs = b_cs[k], cl = b_cl[k];
                if (!st.have_seg) {
                    st.have_seg = 1; st.first_fe0 = code0; st.seg_fe0 = code0; st.seg_start_c = st.c;
                } else if (RF_UNLIKELY(code0 < st.seg_fe0)) {
                    if (use_nt_model) _mm_sfence();
                    *fault_out = 1; return 0;
                } else if (code0 > st.seg_fe0) {
                    if (RF_UNLIKELY(code0 > st.seg_fe0 + 1ULL)) st.non_dense0 = 1;
                    if (RF_UNLIKELY(rf_stream_3fe_finish_seg(st.seg_start_c, st.seg_k, drop_singletons, want_gram, r, r_pad, c0p, seg_sum, seg_d, seg_cs, seg_cl, fu_s, fu_l, b1_gram, b1sq, rhs_s, rhs_l) != 0)) {
                        if (use_nt_model) _mm_sfence();
                        *fault_out = 1; return 0;
                    }
                    st.g0++; st.seg_fe0 = code0; st.seg_start_c = st.c; st.seg_k = 0;
                    seg_sum[0] = 0.0; seg_sum[1] = 0.0; seg_sum[2] = 0.0;
                }
                st.last_fe0 = code0;
                const double *zp = bmod + (size_t)k * (size_t)r;
                double d_row[3];
                for (int j = 0; j < r; j++) {
                    double zv = zp[j];
                    double dv = zv - c0p[j];
                    d_row[j] = dv;
                    wsum[j] += zv; sum_d[j] += dv; sum_d2[j] += dv * dv; sum_raw2[j] += zv * zv; seg_sum[j] += dv;
                }
                if (RF_UNLIKELY(model_out != NULL)) {
                    double * restrict mo = model_out + (size_t)st.c * (size_t)r;
                    for (int j = 0; j < r; j++) mo[j] = d_row[j];
                }
                if (want_gram) {
                    for (int a = 0; a < r; a++) {
                        double da = d_row[a];
                        double *gr = g_xx + (size_t)a * (size_t)r;
                        for (int b = a; b < r; b++) gr[b] += da * d_row[b];
                    }
                }
                if (st.seg_k < 64ULL) {
                    seg_cs[st.seg_k] = (uint8_t)cs;
                    seg_cl[st.seg_k] = cl;
                    for (int j = 0; j < r; j++) seg_d[(size_t)st.seg_k * 12u + (size_t)j] = d_row[j];
                } else {
                    if (RF_UNLIKELY(st.seg_k == 64ULL)) {
                        for (int p = 0; p < 64; p++) {
                            double *rs = rhs_s + (size_t)seg_cs[p] * (size_t)r_pad;
                            double *rl = rhs_l + (size_t)seg_cl[p] * (size_t)r_pad;
                            const double *dp2 = seg_d + (size_t)p * 12u;
                            for (int j = 0; j < r; j++) { rs[j] += dp2[j]; rl[j] += dp2[j]; }
                        }
                    }
                    double *rs = rhs_s + (size_t)cs * (size_t)r_pad;
                    double *rl = rhs_l + (size_t)cl * (size_t)r_pad;
                    for (int j = 0; j < r; j++) { rs[j] += d_row[j]; rl[j] += d_row[j]; }
                }
                st.seg_k++; st.c++;
            }
        }
        o_base += nb;
    }
    if (n_id10_buf > 0) {
        rf_syrk_gd_buf(seg_s_id10, n_id10_buf, 11, b1g_id10_pad);
    }
    if (st.have_seg) {
        if (r >= 4) {
            if (st.seg_k <= 100ULL) {
                for (int pj = 0; pj < 8; pj++) seg_cl[(int)st.seg_k + pj] = 0u;
            }
            if (RF_UNLIKELY(rf_stream_3fe_finish_seg_avx2_cold(
                st.seg_start_c, st.seg_k, drop_singletons, want_gram, r, r_pad, c0p, st.ss, seg_d, seg_cs32, seg_cl,
                fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l) != 0)) {
                if (use_nt_model) _mm_sfence();
                *fault_out = 1; return 0;
            }
        } else {
            if (RF_UNLIKELY(rf_stream_3fe_finish_seg(st.seg_start_c, st.seg_k, drop_singletons, want_gram, r, r_pad, c0p, seg_sum, seg_d, seg_cs, seg_cl, fu_s, fu_l, b1_gram, b1sq, rhs_s, rhs_l) != 0)) {
                if (use_nt_model) _mm_sfence();
                *fault_out = 1; return 0;
            }
        }
        st.g0++;
    }
    if (r >= 4) {
        for (int j = 0; j < r; j++) {
            wsum[j] = w_p[j]; sum_d[j] = d_p[j];
            sum_d2[j] = d2_p[j]; sum_raw2[j] = r2_p[j];
            b1sq[j] = b1sq_p[j];
        }
        if (want_gram) {
            for (int a = 0; a < r; a++) {
                for (int b = a; b < r; b++) {
                    g_xx[a * r + b] = gxx_pad[a * 12 + b];
                    b1_gram[a * r + b] = b1g_pad[a * 12 + b] + 0.1 * b1g_id10_pad[a * 12 + b];
                }
            }
        }
    }
    minmax_s[0] = dmin_s; minmax_s[1] = dmax_s;
    minmax_l[0] = dmin_l; minmax_l[1] = dmax_l;
    *n_obs_out = st.c; *g0_out = st.g0; *first_fe0_out = st.first_fe0; *last_fe0_out = st.last_fe0; *non_dense0_out = st.non_dense0;
    if (use_nt_model) _mm_sfence();
    return 0;
}

static inline __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"))) void rf_syrk_gd_buf_avx512(
    const double * restrict p_base,
    int nb,
    int r,
    int gd_stride,
    double * restrict gxx_pad
) {
    if (r <= 8) {
        if (r == 6) {
            __m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd(), c2 = _mm512_setzero_pd();
            __m512d c3 = _mm512_setzero_pd(), c4 = _mm512_setzero_pd(), c5 = _mm512_setzero_pd();
            const double *p = p_base;
            for (int k = 0; k < nb; k++, p += 8) {
                __m512d vb = _mm512_load_pd(p);
                c0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vb, c0);
                c1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vb, c1);
                c2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vb, c2);
                c3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vb, c3);
                c4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vb, c4);
                c5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vb, c5);
            }
            _mm512_store_pd(gxx_pad + 0 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 0 * 16), c0));
            _mm512_store_pd(gxx_pad + 1 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 1 * 16), c1));
            _mm512_store_pd(gxx_pad + 2 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 2 * 16), c2));
            _mm512_store_pd(gxx_pad + 3 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 3 * 16), c3));
            _mm512_store_pd(gxx_pad + 4 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 4 * 16), c4));
            _mm512_store_pd(gxx_pad + 5 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 5 * 16), c5));
        } else if (r == 4) {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd(), c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
            const double *p = p_base;
            for (int k = 0; k < nb; k++, p += 8) {
                __m256d vb = _mm256_load_pd(p);
                c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 0), vb, c0);
                c1 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 1), vb, c1);
                c2 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 2), vb, c2);
                c3 = _mm256_fmadd_pd(_mm256_broadcast_sd(p + 3), vb, c3);
            }
            _mm256_store_pd(gxx_pad + 0 * 16, _mm256_add_pd(_mm256_load_pd(gxx_pad + 0 * 16), c0));
            _mm256_store_pd(gxx_pad + 1 * 16, _mm256_add_pd(_mm256_load_pd(gxx_pad + 1 * 16), c1));
            _mm256_store_pd(gxx_pad + 2 * 16, _mm256_add_pd(_mm256_load_pd(gxx_pad + 2 * 16), c2));
            _mm256_store_pd(gxx_pad + 3 * 16, _mm256_add_pd(_mm256_load_pd(gxx_pad + 3 * 16), c3));
        } else if (r == 8) {
            __m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd(), c2 = _mm512_setzero_pd(), c3 = _mm512_setzero_pd();
            __m512d c4 = _mm512_setzero_pd(), c5 = _mm512_setzero_pd(), c6 = _mm512_setzero_pd(), c7 = _mm512_setzero_pd();
            const double *p = p_base;
            for (int k = 0; k < nb; k++, p += 8) {
                __m512d vb = _mm512_load_pd(p);
                c0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vb, c0);
                c1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vb, c1);
                c2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vb, c2);
                c3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vb, c3);
                c4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vb, c4);
                c5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vb, c5);
                c6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vb, c6);
                c7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vb, c7);
            }
            _mm512_store_pd(gxx_pad + 0 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 0 * 16), c0));
            _mm512_store_pd(gxx_pad + 1 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 1 * 16), c1));
            _mm512_store_pd(gxx_pad + 2 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 2 * 16), c2));
            _mm512_store_pd(gxx_pad + 3 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 3 * 16), c3));
            _mm512_store_pd(gxx_pad + 4 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 4 * 16), c4));
            _mm512_store_pd(gxx_pad + 5 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 5 * 16), c5));
            _mm512_store_pd(gxx_pad + 6 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 6 * 16), c6));
            _mm512_store_pd(gxx_pad + 7 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 7 * 16), c7));
        } else {
            for (int a = 0; a < r; a++) {
                __m512d ca = _mm512_setzero_pd();
                const double *p = p_base;
                for (int k = 0; k < nb; k++, p += gd_stride) ca = _mm512_fmadd_pd(_mm512_set1_pd(p[a]), _mm512_load_pd(p), ca);
                _mm512_store_pd(gxx_pad + (size_t)a * 16u, _mm512_add_pd(_mm512_load_pd(gxx_pad + (size_t)a * 16u), ca));
            }
        }
        return;
    }
    /* r > 8: gd_stride == 16. */
    if (r == 11) {
        __m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd(), c2 = _mm512_setzero_pd(), c3 = _mm512_setzero_pd();
        __m512d c4 = _mm512_setzero_pd(), c5 = _mm512_setzero_pd(), c6 = _mm512_setzero_pd(), c7 = _mm512_setzero_pd();
        __m512d c8 = _mm512_setzero_pd(), c9 = _mm512_setzero_pd(), c10 = _mm512_setzero_pd();
        __m256d d8 = _mm256_setzero_pd(), d9 = _mm256_setzero_pd(), d10 = _mm256_setzero_pd();
        const double *p = p_base;
        for (int k = 0; k < nb; k++, p += 16) {
            __m512d vb0 = _mm512_load_pd(p);
            __m256d vb1 = _mm256_load_pd(p + 8);
            __m512d b8 = _mm512_set1_pd(p[8]);
            __m512d b9 = _mm512_set1_pd(p[9]);
            __m512d b10 = _mm512_set1_pd(p[10]);
            c0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vb0, c0);
            c1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vb0, c1);
            c2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vb0, c2);
            c3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vb0, c3);
            c4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vb0, c4);
            c5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vb0, c5);
            c6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vb0, c6);
            c7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vb0, c7);
            c8 = _mm512_fmadd_pd(b8, vb0, c8);
            c9 = _mm512_fmadd_pd(b9, vb0, c9);
            c10 = _mm512_fmadd_pd(b10, vb0, c10);
            d8 = _mm256_fmadd_pd(_mm512_castpd512_pd256(b8), vb1, d8);
            d9 = _mm256_fmadd_pd(_mm512_castpd512_pd256(b9), vb1, d9);
            d10 = _mm256_fmadd_pd(_mm512_castpd512_pd256(b10), vb1, d10);
        }
        _mm512_store_pd(gxx_pad + 0 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 0 * 16), c0));
        _mm512_store_pd(gxx_pad + 1 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 1 * 16), c1));
        _mm512_store_pd(gxx_pad + 2 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 2 * 16), c2));
        _mm512_store_pd(gxx_pad + 3 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 3 * 16), c3));
        _mm512_store_pd(gxx_pad + 4 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 4 * 16), c4));
        _mm512_store_pd(gxx_pad + 5 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 5 * 16), c5));
        _mm512_store_pd(gxx_pad + 6 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 6 * 16), c6));
        _mm512_store_pd(gxx_pad + 7 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 7 * 16), c7));
        RF_ALIGN64 double t8[8], t9[8], t10[8];
        _mm512_store_pd(t8, c8);
        _mm512_store_pd(t9, c9);
        _mm512_store_pd(t10, c10);
        for (int a = 0; a < 8; a++) {
            gxx_pad[a * 16 + 8] += t8[a];
            gxx_pad[a * 16 + 9] += t9[a];
            gxx_pad[a * 16 + 10] += t10[a];
        }
        _mm256_store_pd(gxx_pad + 8 * 16 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 8 * 16 + 8), d8));
        _mm256_store_pd(gxx_pad + 9 * 16 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 9 * 16 + 8), d9));
        _mm256_store_pd(gxx_pad + 10 * 16 + 8, _mm256_add_pd(_mm256_load_pd(gxx_pad + 10 * 16 + 8), d10));
        return;
    }
    /* General r > 8: Strip 0 cols 0..8 (rows 0..8), then Strip 1 cols 8..12. */
    {
        __m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd(), c2 = _mm512_setzero_pd(), c3 = _mm512_setzero_pd();
        __m512d c4 = _mm512_setzero_pd(), c5 = _mm512_setzero_pd(), c6 = _mm512_setzero_pd(), c7 = _mm512_setzero_pd();
        const double *p = p_base;
        for (int k = 0; k < nb; k++, p += 16) {
            __m512d vb = _mm512_load_pd(p);
            c0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vb, c0);
            c1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vb, c1);
            c2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vb, c2);
            c3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vb, c3);
            c4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vb, c4);
            c5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vb, c5);
            c6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vb, c6);
            c7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vb, c7);
        }
        _mm512_store_pd(gxx_pad + 0 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 0 * 16), c0));
        _mm512_store_pd(gxx_pad + 1 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 1 * 16), c1));
        _mm512_store_pd(gxx_pad + 2 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 2 * 16), c2));
        _mm512_store_pd(gxx_pad + 3 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 3 * 16), c3));
        _mm512_store_pd(gxx_pad + 4 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 4 * 16), c4));
        _mm512_store_pd(gxx_pad + 5 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 5 * 16), c5));
        _mm512_store_pd(gxx_pad + 6 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 6 * 16), c6));
        _mm512_store_pd(gxx_pad + 7 * 16, _mm512_add_pd(_mm512_load_pd(gxx_pad + 7 * 16), c7));
    }
    for (int a = 0; a < r; a++) {
        __m256d ca = _mm256_setzero_pd();
        const double *p = p_base;
        for (int k = 0; k < nb; k++, p += 16) ca = _mm256_fmadd_pd(_mm256_broadcast_sd(p + a), _mm256_load_pd(p + 8), ca);
        _mm256_store_pd(gxx_pad + (size_t)a * 16u + 8u, _mm256_add_pd(_mm256_load_pd(gxx_pad + (size_t)a * 16u + 8u), ca));
    }
}

static inline __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"))) int rf_stream_3fe_finish_seg_avx512(
    uint64_t seg_start_c,
    uint64_t seg_k,
    int drop_singletons,
    int want_gram,
    int r,
    int r_pad,
    const double * restrict c0p,
    __m512d ss0,
    __m256d ss1,
    const double * restrict seg_d,
    const uint8_t * restrict seg_cs,
    uint32_t * restrict seg_cl,
    const uint32_t * restrict next_cl,
    int n_next,
    const uint32_t * restrict fu_s,
    const uint32_t * restrict fu_l,
    double * restrict b1g_pad,
    double * restrict b1sq_p,
    double * restrict rhs_s,
    double * restrict rhs_l
) {
    if (RF_UNLIKELY(drop_singletons && seg_k == 1ULL)) return -1;
    double inv_k = 1.0 / (double)seg_k;
    __m512d inv_kv = _mm512_set1_pd(inv_k);
    __m512d kdv = _mm512_set1_pd((double)seg_k);
    __m512d m0 = _mm512_mul_pd(ss0, inv_kv);
    __m512d r0 = _mm512_fmadd_pd(kdv, _mm512_load_pd(c0p), ss0);
    _mm512_store_pd(b1sq_p, _mm512_fmadd_pd(_mm512_mul_pd(inv_kv, r0), r0, _mm512_load_pd(b1sq_p)));

    __m256d m1 = _mm256_setzero_pd();
    if (r > 8) {
        __m256d inv_kv4 = _mm512_castpd512_pd256(inv_kv);
        __m256d kdv4 = _mm512_castpd512_pd256(kdv);
        m1 = _mm256_mul_pd(ss1, inv_kv4);
        __m256d r1 = _mm256_fmadd_pd(kdv4, _mm256_load_pd(c0p + 8), ss1);
        _mm256_store_pd(b1sq_p + 8, _mm256_fmadd_pd(_mm256_mul_pd(inv_kv4, r1), r1, _mm256_load_pd(b1sq_p + 8)));
    }
    if (want_gram) {
        RF_ALIGN64 double seg_mean[16];
        _mm512_store_pd(seg_mean, m0);
        _mm256_store_pd(seg_mean + 8, m1);
        _mm256_store_pd(seg_mean + 12, _mm256_setzero_pd());
        if (r <= 8) {
            for (int a = 0; a < r; a++) {
                __m512d sa = _mm512_set1_pd(seg_mean[a]);
                double * restrict br = b1g_pad + (size_t)a * 16u;
                _mm512_store_pd(br, _mm512_fmadd_pd(sa, ss0, _mm512_load_pd(br)));
            }
        } else {
            for (int a = 0; a < 8; a++) {
                __m512d sa = _mm512_set1_pd(seg_mean[a]);
                __m256d sa4 = _mm512_castpd512_pd256(sa);
                double * restrict br = b1g_pad + (size_t)a * 16u;
                _mm512_store_pd(br, _mm512_fmadd_pd(sa, ss0, _mm512_load_pd(br)));
                _mm256_store_pd(br + 8, _mm256_fmadd_pd(sa4, ss1, _mm256_load_pd(br + 8)));
            }
            for (int a = 8; a < r; a++) {
                __m256d sa4 = _mm256_set1_pd(seg_mean[a]);
                double * restrict br = b1g_pad + (size_t)a * 16u;
                _mm256_store_pd(br + 8, _mm256_fmadd_pd(sa4, ss1, _mm256_load_pd(br + 8)));
            }
        }
    }
    if (seg_k <= 64ULL) {
        int nk = (int)seg_k;
        for (int pj = 0; pj < 4; pj++) {
            seg_cl[nk + pj] = (pj < n_next) ? next_cl[pj] : 0u;
        }
        if (r_pad == 12) {
            for (int p = 0; p < nk; p++) {
                const double * restrict rl_pf = rhs_l + (size_t)seg_cl[p + 4] * 12u;
                _mm_prefetch((const char *)rl_pf, _MM_HINT_T0);
                _mm_prefetch((const char *)(rl_pf + 8), _MM_HINT_T0);
                double * restrict rs = rhs_s + (size_t)seg_cs[p] * 12u;
                double * restrict rl = rhs_l + (size_t)seg_cl[p] * 12u;
                const double * restrict dp = seg_d + (size_t)p * 16u;
                __m512d d0 = _mm512_sub_pd(_mm512_load_pd(dp), m0);
                __m256d d1 = _mm256_sub_pd(_mm256_load_pd(dp + 8), m1);
                _mm512_storeu_pd(rs, _mm512_add_pd(_mm512_loadu_pd(rs), d0));
                _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), d1));
                _mm512_storeu_pd(rl, _mm512_add_pd(_mm512_loadu_pd(rl), d0));
                _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), d1));
            }
        } else if (r_pad == 8) {
            for (int p = 0; p < nk; p++) {
                _mm_prefetch((const char *)(rhs_l + (size_t)seg_cl[p + 4] * 8u), _MM_HINT_T0);
                double * restrict rs = rhs_s + (size_t)seg_cs[p] * 8u;
                double * restrict rl = rhs_l + (size_t)seg_cl[p] * 8u;
                __m512d d0 = _mm512_sub_pd(_mm512_load_pd(seg_d + (size_t)p * 8u), m0);
                _mm512_storeu_pd(rs, _mm512_add_pd(_mm512_loadu_pd(rs), d0));
                _mm512_storeu_pd(rl, _mm512_add_pd(_mm512_loadu_pd(rl), d0));
            }
        } else {
            __m256d m0_4 = _mm512_castpd512_pd256(m0);
            for (int p = 0; p < nk; p++) {
                _mm_prefetch((const char *)(rhs_l + (size_t)seg_cl[p + 4] * 4u), _MM_HINT_T0);
                double * restrict rs = rhs_s + (size_t)seg_cs[p] * 4u;
                double * restrict rl = rhs_l + (size_t)seg_cl[p] * 4u;
                __m256d d0 = _mm256_sub_pd(_mm256_load_pd(seg_d + (size_t)p * 8u), m0_4);
                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), d0));
                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), d0));
            }
        }
    } else {
        if (r_pad == 4) {
            __m256d m0_4 = _mm512_castpd512_pd256(m0);
            for (uint64_t p = seg_start_c; p < seg_start_c + seg_k; p++) {
                double * restrict rs = rhs_s + (size_t)fu_s[p] * 4u;
                double * restrict rl = rhs_l + (size_t)fu_l[p] * 4u;
                _mm256_storeu_pd(rs, _mm256_sub_pd(_mm256_loadu_pd(rs), m0_4));
                _mm256_storeu_pd(rl, _mm256_sub_pd(_mm256_loadu_pd(rl), m0_4));
            }
        } else {
            for (uint64_t p = seg_start_c; p < seg_start_c + seg_k; p++) {
                double * restrict rs = rhs_s + (size_t)fu_s[p] * (size_t)r_pad;
                double * restrict rl = rhs_l + (size_t)fu_l[p] * (size_t)r_pad;
                _mm512_storeu_pd(rs, _mm512_sub_pd(_mm512_loadu_pd(rs), m0));
                _mm512_storeu_pd(rl, _mm512_sub_pd(_mm512_loadu_pd(rl), m0));
                if (r > 8) {
                    _mm256_storeu_pd(rs + 8, _mm256_sub_pd(_mm256_loadu_pd(rs + 8), m1));
                    _mm256_storeu_pd(rl + 8, _mm256_sub_pd(_mm256_loadu_pd(rl + 8), m1));
                }
            }
        }
    }
    return 0;
}

static inline __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"))) int rf_stream_3fe_finish_seg_r2_avx512(
    uint64_t seg_start_c,
    uint64_t seg_k,
    int drop_singletons,
    int want_gram,
    __m128d vc0,
    __m128d ss,
    const double * restrict seg_d2,
    const uint8_t * restrict seg_cs,
    uint32_t * restrict seg_cl,
    const uint32_t * restrict next_cl,
    int n_next,
    const uint32_t * restrict fu_s,
    const uint32_t * restrict fu_l,
    double * restrict b1g00,
    double * restrict b1g01,
    double * restrict b1g11,
    __m128d * restrict vb1sq,
    double * restrict rhs_s,
    double * restrict rhs_l
) {
    if (RF_UNLIKELY(drop_singletons && seg_k == 1ULL)) return -1;
    double inv_k = 1.0 / (double)seg_k;
    __m128d inv_kv = _mm_set1_pd(inv_k);
    __m128d kdv = _mm_set1_pd((double)seg_k);
    __m128d m = _mm_mul_pd(ss, inv_kv);
    __m128d raw = _mm_fmadd_pd(kdv, vc0, ss);
    *vb1sq = _mm_fmadd_pd(_mm_mul_pd(inv_kv, raw), raw, *vb1sq);
    if (want_gram) {
        double s0 = _mm_cvtsd_f64(ss);
        double s1 = _mm_cvtsd_f64(_mm_unpackhi_pd(ss, ss));
        double m0 = _mm_cvtsd_f64(m);
        double m1 = _mm_cvtsd_f64(_mm_unpackhi_pd(m, m));
        *b1g00 += m0 * s0;
        *b1g01 += m0 * s1;
        *b1g11 += m1 * s1;
    }
    if (seg_k <= 64ULL) {
        int nk = (int)seg_k;
        if (nk == 10) {
            uint64_t cs07;
            memcpy(&cs07, seg_cs, 8);
            if (cs07 == 0x0706050403020100ULL && seg_cs[8] == 8u && seg_cs[9] == 9u) {
                uint32_t cl0 = seg_cl[0];
                __m256i vcl07 = _mm256_loadu_si256((const __m256i *)seg_cl);
                __m256i vexp = _mm256_add_epi32(_mm256_set1_epi32((int)cl0), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                if (_mm256_cmpeq_epi32_mask(vcl07, vexp) == (__mmask8)0xFFu && seg_cl[8] == cl0 + 8u && seg_cl[9] == cl0 + 9u) {
                    if (n_next > 0) {
                        const double * restrict rl_pf = rhs_l + (size_t)next_cl[0] * 2u;
                        _mm_prefetch((const char *)rl_pf, _MM_HINT_T0);
                        _mm_prefetch((const char *)(rl_pf + 8), _MM_HINT_T0);
                        _mm_prefetch((const char *)(rl_pf + 16), _MM_HINT_T0);
                    }
                    __m256d m4 = _mm256_set_m128d(m, m);
                    __m512d m8 = _mm512_broadcast_f64x4(m4);
                    __m512d d0 = _mm512_sub_pd(_mm512_load_pd(seg_d2), m8);
                    __m512d d1 = _mm512_sub_pd(_mm512_load_pd(seg_d2 + 8), m8);
                    __m256d d2 = _mm256_sub_pd(_mm256_load_pd(seg_d2 + 16), m4);
                    _mm512_storeu_pd(rhs_s, _mm512_add_pd(_mm512_loadu_pd(rhs_s), d0));
                    _mm512_storeu_pd(rhs_s + 8, _mm512_add_pd(_mm512_loadu_pd(rhs_s + 8), d1));
                    _mm256_storeu_pd(rhs_s + 16, _mm256_add_pd(_mm256_loadu_pd(rhs_s + 16), d2));
                    double * restrict rl = rhs_l + (size_t)cl0 * 2u;
                    _mm512_storeu_pd(rl, _mm512_add_pd(_mm512_loadu_pd(rl), d0));
                    _mm512_storeu_pd(rl + 8, _mm512_add_pd(_mm512_loadu_pd(rl + 8), d1));
                    _mm256_storeu_pd(rl + 16, _mm256_add_pd(_mm256_loadu_pd(rl + 16), d2));
                    return 0;
                }
            }
        }
        for (int pj = 0; pj < 4; pj++) {
            seg_cl[nk + pj] = (pj < n_next) ? next_cl[pj] : 0u;
        }
        for (int p = 0; p < nk; p++) {
            _mm_prefetch((const char *)(rhs_l + (size_t)seg_cl[p + 4] * 2u), _MM_HINT_T0);
            double * restrict rs = rhs_s + (size_t)seg_cs[p] * 2u;
            double * restrict rl = rhs_l + (size_t)seg_cl[p] * 2u;
            __m128d dp = _mm_sub_pd(_mm_load_pd(seg_d2 + (size_t)p * 2u), m);
            _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), dp));
            _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), dp));
        }
    } else {
        for (uint64_t p = seg_start_c; p < seg_start_c + seg_k; p++) {
            double * restrict rs = rhs_s + (size_t)fu_s[p] * 2u;
            double * restrict rl = rhs_l + (size_t)fu_l[p] * 2u;
            _mm_storeu_pd(rs, _mm_sub_pd(_mm_loadu_pd(rs), m));
            _mm_storeu_pd(rl, _mm_sub_pd(_mm_loadu_pd(rl), m));
        }
    }
    return 0;
}

static RF_NOINLINE __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"))) int rf_stream_ols_3fe_noblock_r2_avx512(
    int o1, int o2,
    int fv0, double fb0, uint32_t *fu0,
    int fv_s, double fb_s, uint32_t span_s, uint32_t *fu_s,
    int fv_l, double fb_l, uint32_t span_l, uint32_t *fu_l,
    const int *bv_in, const double *c0_in, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *non_dense0_out, uint32_t *cnt_s, uint32_t *cnt_l,
    uint32_t *minmax_s, uint32_t *minmax_l,
    double *sum_d, double *sum_d2, double *sum_raw2, double *wsum,
    double *g_xx, double *b1_gram, double *b1sq,
    double *rhs_s, double *rhs_l, double *model_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    const int b0 = bv_in[0], b1 = bv_in[1];
    const int want_gram = (model_out == NULL);

    RF_ALIGN64 double bf0[64], bfs[64], bfl[64], bmod[64 * 2 + 8];
    RF_ALIGN64 uint32_t b_c0[64], b_cs[64], b_cl[64];
    RF_ALIGN64 double gd2[64 * 2];
    RF_ALIGN64 double seg_d2[64 * 2];
    RF_ALIGN64 uint8_t seg_cs[64];
    RF_ALIGN64 uint32_t seg_cl[68];

    uint32_t dmin_s = span_s, dmax_s = 0u, dmin_l = span_l, dmax_l = 0u;
    int have_seg = 0, non_dense0 = 0;
    uint64_t seg_fe0 = 0, seg_k = 0, seg_start_c = 0, g0 = 0, c = 0, first_fe0 = 0, last_fe0 = 0;

    __m256i vmin_s = _mm256_set1_epi32((int)span_s), vmax_s = _mm256_setzero_si256();
    __m256i vmin_l = _mm256_set1_epi32((int)span_l), vmax_l = _mm256_setzero_si256();
    const __m256i v_ramp8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_one8 = _mm256_set1_epi32(1);

    const __m128d vc0_r2 = _mm_loadu_pd(c0_in);
    const __m512d vc0_r2_8 = _mm512_broadcast_f64x4(_mm256_set_m128d(vc0_r2, vc0_r2));
    __m128d vw_2 = _mm_loadu_pd(wsum);
    __m128d vd_2 = _mm_loadu_pd(sum_d);
    __m128d v2_2 = _mm_loadu_pd(sum_d2);
    __m128d vr_2 = _mm_loadu_pd(sum_raw2);
    __m128d vb1sq_2 = _mm_loadu_pd(b1sq);
    __m128d vgdiag_2 = want_gram ? _mm_set_pd(g_xx[3], g_xx[0]) : _mm_setzero_pd();
    double g01_2 = want_gram ? g_xx[1] : 0.0;
    double b1g00_2 = want_gram ? b1_gram[0] : 0.0;
    double b1g01_2 = want_gram ? b1_gram[1] : 0.0;
    double b1g11_2 = want_gram ? b1_gram[3] : 0.0;
    __m128d ss_2 = _mm_setzero_pd();

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        ST_retcode err_rc = 0;
        {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_s, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_l, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(b0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(b1, o, &tmp); if (rc) return -(int)rc;
            }
            return -198;
        }
        int bad = 0;
        {
            const __m512d vmv_z = _mm512_set1_pd(mv);
            const __m512d vfb0_z = _mm512_set1_pd(fb0);
            const __m512d vfbs_z = _mm512_set1_pd(fb_s);
            const __m512d vfbl_z = _mm512_set1_pd(fb_l);
            const __m256i vcap0_u32 = _mm256_set1_epi32(2147483647);
            const uint32_t caps_u32 = (span_s > 2147483648u) ? 2147483648u : span_s;
            const uint32_t capl_u32 = (span_l > 2147483648u) ? 2147483648u : span_l;
            const __m256i vcaps_u32 = _mm256_set1_epi32((int)caps_u32);
            const __m256i vcapl_u32 = _mm256_set1_epi32((int)capl_u32);
            int k = 0;
            for (; k + 8 <= nb; k += 8) {
                __m512d v0 = _mm512_load_pd(&bf0[k]);
                __m512d vs = _mm512_load_pd(&bfs[k]);
                __m512d vl = _mm512_load_pd(&bfl[k]);
                __m512d d0 = _mm512_sub_pd(v0, vfb0_z);
                __m512d ds = _mm512_sub_pd(vs, vfbs_z);
                __m512d dl = _mm512_sub_pd(vl, vfbl_z);
                __m256i ci0 = _mm512_cvttpd_epi32(d0);
                __m256i cis = _mm512_cvttpd_epi32(ds);
                __m256i cil = _mm512_cvttpd_epi32(dl);
                __mmask8 bad0 = _mm512_cmp_pd_mask(d0, _mm512_cvtepi32_pd(ci0), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(ci0, vcap0_u32, _MM_CMPINT_NLT);
                __mmask8 bads = _mm512_cmp_pd_mask(ds, _mm512_cvtepi32_pd(cis), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(cis, vcaps_u32, _MM_CMPINT_NLT);
                __mmask8 badl = _mm512_cmp_pd_mask(dl, _mm512_cvtepi32_pd(cil), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(cil, vcapl_u32, _MM_CMPINT_NLT);
                if (RF_UNLIKELY((bad0 | bads | badl) != 0)) {
                    bad = 1; break;
                }
                _mm256_store_si256((__m256i *)(b_c0 + k), ci0);
                _mm256_store_si256((__m256i *)(b_cs + k), cis);
                _mm256_store_si256((__m256i *)(b_cl + k), cil);
                _mm256_storeu_si256((__m256i *)(fu0 + c + k), ci0);
                _mm256_storeu_si256((__m256i *)(fu_s + c + k), cis);
                _mm256_storeu_si256((__m256i *)(fu_l + c + k), cil);
                vmin_s = _mm256_min_epu32(vmin_s, cis);
                vmax_s = _mm256_max_epu32(vmax_s, cis);
                vmin_l = _mm256_min_epu32(vmin_l, cil);
                vmax_l = _mm256_max_epu32(vmax_l, cil);
                __m128i s_lo = _mm256_castsi256_si128(cis);
                __m128i s_hi = _mm256_extracti128_si256(cis, 1);
                cnt_s[(uint32_t)_mm_cvtsi128_si32(s_lo)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_lo, 1)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_lo, 2)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_lo, 3)]++;
                cnt_s[(uint32_t)_mm_cvtsi128_si32(s_hi)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_hi, 1)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_hi, 2)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_hi, 3)]++;
                __m128i l_lo = _mm256_castsi256_si128(cil);
                uint32_t cl0 = (uint32_t)_mm_cvtsi128_si32(l_lo);
                if (RF_LIKELY(_mm256_cmpeq_epi32_mask(cil, _mm256_add_epi32(_mm256_set1_epi32((int)cl0), v_ramp8)) == (__mmask8)0xFFu)) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(cnt_l + cl0));
                    _mm256_storeu_si256((__m256i *)(cnt_l + cl0), _mm256_add_epi32(vc, v_one8));
                } else {
                    __m128i l_hi = _mm256_extracti128_si256(cil, 1);
                    cnt_l[cl0]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_lo, 1)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_lo, 2)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_lo, 3)]++;
                    cnt_l[(uint32_t)_mm_cvtsi128_si32(l_hi)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_hi, 1)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_hi, 2)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_hi, 3)]++;
                }
            }
            if (!bad) {
                for (; k < nb; k++) {
                    double v0 = bf0[k], vs = bfs[k], vl = bfl[k];
                    double d0 = v0 - fb0, ds = vs - fb_s, dl = vl - fb_l;
                    if (v0 >= mv || vs >= mv || vl >= mv || isnan(v0) || isnan(vs) || isnan(vl)
                        || !(d0 >= 0.0 && d0 < 4294967294.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl >= 0.0 && dl < (double)span_l)) {
                        bad = 1; break;
                    }
                    uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cli = (uint32_t)dl;
                    if ((double)c0i != d0 || (double)csi != ds || (double)cli != dl) { bad = 1; break; }
                    b_c0[k] = c0i; b_cs[k] = csi; b_cl[k] = cli;
                    fu0[c + k] = c0i; fu_s[c + k] = csi; fu_l[c + k] = cli;
                    cnt_s[csi]++; cnt_l[cli]++;
                    if (csi < dmin_s) dmin_s = csi;
                    if (csi > dmax_s) dmax_s = csi;
                    if (cli < dmin_l) dmin_l = cli;
                    if (cli > dmax_l) dmax_l = cli;
                }
                int tot_dbl = nb * 2, i = 0;
                __mmask8 bad_m = 0;
                for (; i + 32 <= tot_dbl; i += 32) {
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i), vmv_z, _CMP_NLT_UQ);
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 8), vmv_z, _CMP_NLT_UQ);
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 16), vmv_z, _CMP_NLT_UQ);
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 24), vmv_z, _CMP_NLT_UQ);
                }
                for (; i + 8 <= tot_dbl; i += 8) {
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i), vmv_z, _CMP_NLT_UQ);
                }
                for (; i < tot_dbl; i++) bad |= (bmod[i] >= mv || isnan(bmod[i]));
                bad |= (bad_m != 0);
            }
        }
        if (RF_UNLIKELY(bad)) { *fault_out = 1; return 0; }

        const double * restrict zp = bmod;
        double * restrict dp = gd2;
        if (want_gram) {
            __m512d vw_8 = _mm512_setzero_pd(), vr_8 = _mm512_setzero_pd();
            __m512d vd_8 = _mm512_setzero_pd(), v2_8 = _mm512_setzero_pd(), vg01_8 = _mm512_setzero_pd();
            int k = 0;
            for (; k + 4 <= nb; k += 4, zp += 8, dp += 8) {
                __m512d z = _mm512_loadu_pd(zp);
                vw_8 = _mm512_add_pd(vw_8, z);
                vr_8 = _mm512_fmadd_pd(z, z, vr_8);
                __m512d d = _mm512_sub_pd(z, vc0_r2_8);
                vd_8 = _mm512_add_pd(vd_8, d);
                v2_8 = _mm512_fmadd_pd(d, d, v2_8);
                vg01_8 = _mm512_fmadd_pd(d, _mm512_permute_pd(d, 0x55), vg01_8);
                _mm512_store_pd(dp, d);
            }
            if (nb >= 4) {
                __m256d a256;
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vw_8), _mm512_extractf64x4_pd(vw_8, 1));
                vw_2 = _mm_add_pd(vw_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vr_8), _mm512_extractf64x4_pd(vr_8, 1));
                vr_2 = _mm_add_pd(vr_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vd_8), _mm512_extractf64x4_pd(vd_8, 1));
                vd_2 = _mm_add_pd(vd_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(v2_8), _mm512_extractf64x4_pd(v2_8, 1));
                __m128d f2_2 = _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1));
                v2_2 = _mm_add_pd(v2_2, f2_2);
                vgdiag_2 = _mm_add_pd(vgdiag_2, f2_2);
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vg01_8), _mm512_extractf64x4_pd(vg01_8, 1));
                g01_2 += _mm_cvtsd_f64(_mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
            }
            for (; k < nb; k++, zp += 2, dp += 2) {
                __m128d z = _mm_loadu_pd(zp);
                vw_2 = _mm_add_pd(vw_2, z);
                vr_2 = _mm_fmadd_pd(z, z, vr_2);
                __m128d d = _mm_sub_pd(z, vc0_r2);
                vd_2 = _mm_add_pd(vd_2, d);
                v2_2 = _mm_fmadd_pd(d, d, v2_2);
                vgdiag_2 = _mm_fmadd_pd(d, d, vgdiag_2);
                double d0 = _mm_cvtsd_f64(d);
                double d1 = _mm_cvtsd_f64(_mm_unpackhi_pd(d, d));
                g01_2 += d0 * d1;
                _mm_store_pd(dp, d);
            }
        } else {
            double * restrict mo = model_out + (size_t)c * 2u;
            __m512d vw_8 = _mm512_setzero_pd(), vr_8 = _mm512_setzero_pd();
            __m512d vd_8 = _mm512_setzero_pd(), v2_8 = _mm512_setzero_pd();
            int k = 0;
            for (; k + 4 <= nb; k += 4, zp += 8, dp += 8, mo += 8) {
                __m512d z = _mm512_loadu_pd(zp);
                vw_8 = _mm512_add_pd(vw_8, z);
                vr_8 = _mm512_fmadd_pd(z, z, vr_8);
                __m512d d = _mm512_sub_pd(z, vc0_r2_8);
                vd_8 = _mm512_add_pd(vd_8, d);
                v2_8 = _mm512_fmadd_pd(d, d, v2_8);
                _mm512_store_pd(dp, d);
                _mm512_storeu_pd(mo, d);
            }
            if (nb >= 4) {
                __m256d a256;
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vw_8), _mm512_extractf64x4_pd(vw_8, 1));
                vw_2 = _mm_add_pd(vw_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vr_8), _mm512_extractf64x4_pd(vr_8, 1));
                vr_2 = _mm_add_pd(vr_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(vd_8), _mm512_extractf64x4_pd(vd_8, 1));
                vd_2 = _mm_add_pd(vd_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
                a256 = _mm256_add_pd(_mm512_castpd512_pd256(v2_8), _mm512_extractf64x4_pd(v2_8, 1));
                v2_2 = _mm_add_pd(v2_2, _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd(a256, 1)));
            }
            for (; k < nb; k++, zp += 2, dp += 2, mo += 2) {
                __m128d z = _mm_loadu_pd(zp);
                vw_2 = _mm_add_pd(vw_2, z);
                vr_2 = _mm_fmadd_pd(z, z, vr_2);
                __m128d d = _mm_sub_pd(z, vc0_r2);
                vd_2 = _mm_add_pd(vd_2, d);
                v2_2 = _mm_fmadd_pd(d, d, v2_2);
                _mm_store_pd(dp, d);
                _mm_storeu_pd(mo, d);
            }
        }
        if (RF_UNLIKELY(!have_seg)) {
            have_seg = 1; first_fe0 = (uint64_t)b_c0[0]; seg_fe0 = first_fe0; seg_start_c = c;
        }
        for (int k = 0; k < nb; k++) {
            uint64_t code0 = (uint64_t)b_c0[k];
            uint32_t cs = b_cs[k], cl = b_cl[k];
            if (RF_UNLIKELY(code0 != seg_fe0)) {
                if (RF_UNLIKELY(code0 < seg_fe0)) {
                    *fault_out = 1; return 0;
                }
                if (RF_UNLIKELY(code0 > seg_fe0 + 1ULL)) non_dense0 = 1;
                if (RF_UNLIKELY(rf_stream_3fe_finish_seg_r2_avx512(
                    seg_start_c, seg_k, drop_singletons, want_gram, vc0_r2, ss_2, seg_d2, seg_cs, seg_cl,
                    b_cl + k, nb - k, fu_s, fu_l, &b1g00_2, &b1g01_2, &b1g11_2, &vb1sq_2, rhs_s, rhs_l) != 0)) {
                    *fault_out = 1; return 0;
                }
                g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0;
                ss_2 = _mm_setzero_pd();
            }
            last_fe0 = code0;
            __m128d dr = _mm_load_pd(gd2 + (size_t)k * 2u);
            ss_2 = _mm_add_pd(ss_2, dr);
            if (RF_LIKELY(seg_k < 64ULL)) {
                seg_cs[seg_k] = (uint8_t)cs;
                seg_cl[seg_k] = cl;
                _mm_store_pd(seg_d2 + (size_t)seg_k * 2u, dr);
            } else {
                if (RF_UNLIKELY(seg_k == 64ULL)) {
                    for (int p = 0; p < 64; p++) {
                        double * restrict rs = rhs_s + (size_t)seg_cs[p] * 2u;
                        double * restrict rl = rhs_l + (size_t)seg_cl[p] * 2u;
                        __m128d x = _mm_load_pd(seg_d2 + (size_t)p * 2u);
                        _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), x));
                        _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), x));
                    }
                }
                double * restrict rs = rhs_s + (size_t)cs * 2u;
                double * restrict rl = rhs_l + (size_t)cl * 2u;
                _mm_storeu_pd(rs, _mm_add_pd(_mm_loadu_pd(rs), dr));
                _mm_storeu_pd(rl, _mm_add_pd(_mm_loadu_pd(rl), dr));
            }
            seg_k++; c++;
        }
        o_base += nb;
    }
    if (have_seg) {
        if (RF_UNLIKELY(rf_stream_3fe_finish_seg_r2_avx512(
            seg_start_c, seg_k, drop_singletons, want_gram, vc0_r2, ss_2, seg_d2, seg_cs, seg_cl,
            NULL, 0, fu_s, fu_l, &b1g00_2, &b1g01_2, &b1g11_2, &vb1sq_2, rhs_s, rhs_l) != 0)) {
            *fault_out = 1; return 0;
        }
        g0++;
    }
    _mm_storeu_pd(wsum, vw_2);
    _mm_storeu_pd(sum_d, vd_2);
    _mm_storeu_pd(sum_d2, v2_2);
    _mm_storeu_pd(sum_raw2, vr_2);
    _mm_storeu_pd(b1sq, vb1sq_2);
    if (want_gram) {
        double gd_tmp[2];
        _mm_storeu_pd(gd_tmp, vgdiag_2);
        g_xx[0] = gd_tmp[0]; g_xx[1] = g01_2; g_xx[3] = gd_tmp[1];
        b1_gram[0] = b1g00_2; b1_gram[1] = b1g01_2; b1_gram[3] = b1g11_2;
    }
    {
        uint32_t ts[8], tx[8];
        _mm256_storeu_si256((__m256i *)ts, vmin_s);
        _mm256_storeu_si256((__m256i *)tx, vmax_s);
        for (int t = 0; t < 8; t++) {
            if (ts[t] < dmin_s) dmin_s = ts[t];
            if (tx[t] > dmax_s) dmax_s = tx[t];
        }
        _mm256_storeu_si256((__m256i *)ts, vmin_l);
        _mm256_storeu_si256((__m256i *)tx, vmax_l);
        for (int t = 0; t < 8; t++) {
            if (ts[t] < dmin_l) dmin_l = ts[t];
            if (tx[t] > dmax_l) dmax_l = tx[t];
        }
    }
    minmax_s[0] = dmin_s; minmax_s[1] = dmax_s;
    minmax_l[0] = dmin_l; minmax_l[1] = dmax_l;
    *n_obs_out = c; *g0_out = g0; *first_fe0_out = first_fe0; *last_fe0_out = last_fe0; *non_dense0_out = non_dense0;
    return 0;
}

static RF_NOINLINE __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"))) int rf_stream_ols_3fe_noblock_avx512(
    int o1, int o2,
    int fv0, double fb0, uint32_t *fu0,
    int fv_s, double fb_s, uint32_t span_s, uint32_t *fu_s,
    int fv_l, double fb_l, uint32_t span_l, uint32_t *fu_l,
    const int *bv_in, int r, const double *c0_in, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *non_dense0_out, uint32_t *cnt_s, uint32_t *cnt_l,
    uint32_t *minmax_s, uint32_t *minmax_l,
    double *sum_d, double *sum_d2, double *sum_raw2, double *wsum,
    double *g_xx, double *b1_gram, double *b1sq,
    double *rhs_s, double *rhs_l, double *model_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int bv[12];
    RF_ALIGN64 double c0p[16], w_p[16], d_p[16], d2_p[16], r2_p[16], b1sq_p[16];
    RF_ALIGN64 double gxx_pad[12 * 16], b1g_pad[12 * 16];
    memset(c0p, 0, sizeof(c0p)); memset(w_p, 0, sizeof(w_p));
    memset(d_p, 0, sizeof(d_p)); memset(d2_p, 0, sizeof(d2_p));
    memset(r2_p, 0, sizeof(r2_p)); memset(b1sq_p, 0, sizeof(b1sq_p));
    memset(gxx_pad, 0, sizeof(gxx_pad)); memset(b1g_pad, 0, sizeof(b1g_pad));
    for (int j = 0; j < r; j++) {
        bv[j] = bv_in[j]; c0p[j] = c0_in[j];
        w_p[j] = wsum[j]; d_p[j] = sum_d[j];
        d2_p[j] = sum_d2[j]; r2_p[j] = sum_raw2[j];
        b1sq_p[j] = b1sq[j];
    }
    const int r_pad = (r <= 4) ? 4 : (r <= 8) ? 8 : 12;
    const int gd_stride = (r <= 8) ? 8 : 16;
    const int want_gram = (model_out == NULL);
    if (want_gram) {
        for (int a = 0; a < r; a++) {
            for (int b = a; b < r; b++) {
                gxx_pad[a * 16 + b] = g_xx[a * r + b];
                b1g_pad[a * 16 + b] = b1_gram[a * r + b];
            }
        }
    }

    RF_ALIGN64 double bf0[64], bfs[64], bfl[64], bmod[64 * 12 + 16];
    memset(bmod, 0, sizeof(bmod));
    RF_ALIGN64 uint32_t b_c0[64], b_cs[64], b_cl[64];
    RF_ALIGN64 double gd_buf[64 * 16];
    RF_ALIGN64 double seg_d[64 * 16];
    RF_ALIGN64 uint8_t seg_cs[64];
    RF_ALIGN64 uint32_t seg_cl[68];
    const int use_nt_model = (model_out != NULL) && ((o2 - o1) >= 262144);

    uint32_t dmin_s = span_s, dmax_s = 0u, dmin_l = span_l, dmax_l = 0u;
    int have_seg = 0, non_dense0 = 0;
    uint64_t seg_fe0 = 0, seg_k = 0, seg_start_c = 0, g0 = 0, c = 0, first_fe0 = 0, last_fe0 = 0;

    const __m512d vzero_z = _mm512_setzero_pd();
    __m256i vmin_s = _mm256_set1_epi32((int)span_s), vmax_s = _mm256_setzero_si256();
    __m256i vmin_l = _mm256_set1_epi32((int)span_l), vmax_l = _mm256_setzero_si256();
    const __m256i v_ramp8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_one8 = _mm256_set1_epi32(1);

    const __m512d vc0_0 = _mm512_load_pd(c0p);
    const __m256d vc0_1 = _mm256_load_pd(c0p + 8);
    __m512d vw0 = _mm512_load_pd(w_p); __m256d vw1 = _mm256_load_pd(w_p + 8);
    __m512d vd0 = _mm512_load_pd(d_p); __m256d vd1 = _mm256_load_pd(d_p + 8);
    __m512d v20 = _mm512_load_pd(d2_p); __m256d v21 = _mm256_load_pd(d2_p + 8);
    __m512d vr0 = _mm512_load_pd(r2_p); __m256d vr1 = _mm256_load_pd(r2_p + 8);
    __m512d ss0 = vzero_z; __m256d ss1 = _mm256_setzero_pd();
    RF_ALIGN64 uint64_t mask0_bits[8] = {
        (r > 0) ? ~0ULL : 0ULL, (r > 1) ? ~0ULL : 0ULL, (r > 2) ? ~0ULL : 0ULL, (r > 3) ? ~0ULL : 0ULL,
        (r > 4) ? ~0ULL : 0ULL, (r > 5) ? ~0ULL : 0ULL, (r > 6) ? ~0ULL : 0ULL, (r > 7) ? ~0ULL : 0ULL
    };
    const __m512d vmask0 = _mm512_castsi512_pd(_mm512_load_si512((const __m512i *)mask0_bits));
    RF_ALIGN32 uint64_t mask1_bits[4] = {
        (r > 8) ? ~0ULL : 0ULL, (r > 9) ? ~0ULL : 0ULL, (r > 10) ? ~0ULL : 0ULL, (r > 11) ? ~0ULL : 0ULL
    };
    const __m256d vmask1 = _mm256_castsi256_pd(_mm256_load_si256((const __m256i *)mask1_bits));

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        ST_retcode err_rc = 0;
        if (r == 11) {
            const int b0 = bv[0], b1 = bv[1], b2 = bv[2], b3 = bv[3], b4 = bv[4];
            const int b5 = bv[5], b6 = bv[6], b7 = bv[7], b8 = bv[8], b9 = bv[9], b10 = bv[10];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 11) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(b2, o, &rp[2]);
                err_rc |= vdata(b3, o, &rp[3]);
                err_rc |= vdata(b4, o, &rp[4]);
                err_rc |= vdata(b5, o, &rp[5]);
                err_rc |= vdata(b6, o, &rp[6]);
                err_rc |= vdata(b7, o, &rp[7]);
                err_rc |= vdata(b8, o, &rp[8]);
                err_rc |= vdata(b9, o, &rp[9]);
                err_rc |= vdata(b10, o, &rp[10]);
            }
        } else if (r == 6) {
            const int b0 = bv[0], b1 = bv[1], b2 = bv[2], b3 = bv[3], b4 = bv[4], b5 = bv[5];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 6) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
                err_rc |= vdata(b2, o, &rp[2]);
                err_rc |= vdata(b3, o, &rp[3]);
                err_rc |= vdata(b4, o, &rp[4]);
                err_rc |= vdata(b5, o, &rp[5]);
            }
        } else if (r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l, o, &bfl[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            if (use_nt_model) _mm_sfence();
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_s, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_l, o, &tmp); if (rc) return -(int)rc;
                for (int j = 0; j < r; j++) { rc = vdata(bv[j], o, &tmp); if (rc) return -(int)rc; }
            }
            return -198;
        }
        int bad = 0;
        {
            const __m512d vmv_z = _mm512_set1_pd(mv);
            const __m512d vfb0_z = _mm512_set1_pd(fb0);
            const __m512d vfbs_z = _mm512_set1_pd(fb_s);
            const __m512d vfbl_z = _mm512_set1_pd(fb_l);
            const __m256i vcap0_u32 = _mm256_set1_epi32(2147483647);
            const uint32_t caps_u32 = (span_s > 2147483648u) ? 2147483648u : span_s;
            const uint32_t capl_u32 = (span_l > 2147483648u) ? 2147483648u : span_l;
            const __m256i vcaps_u32 = _mm256_set1_epi32((int)caps_u32);
            const __m256i vcapl_u32 = _mm256_set1_epi32((int)capl_u32);
            int k = 0;
            for (; k + 8 <= nb; k += 8) {
                __m512d v0 = _mm512_load_pd(&bf0[k]);
                __m512d vs = _mm512_load_pd(&bfs[k]);
                __m512d vl = _mm512_load_pd(&bfl[k]);
                __m512d d0 = _mm512_sub_pd(v0, vfb0_z);
                __m512d ds = _mm512_sub_pd(vs, vfbs_z);
                __m512d dl = _mm512_sub_pd(vl, vfbl_z);
                __m256i ci0 = _mm512_cvttpd_epi32(d0);
                __m256i cis = _mm512_cvttpd_epi32(ds);
                __m256i cil = _mm512_cvttpd_epi32(dl);
                __mmask8 bad0 = _mm512_cmp_pd_mask(d0, _mm512_cvtepi32_pd(ci0), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(ci0, vcap0_u32, _MM_CMPINT_NLT);
                __mmask8 bads = _mm512_cmp_pd_mask(ds, _mm512_cvtepi32_pd(cis), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(cis, vcaps_u32, _MM_CMPINT_NLT);
                __mmask8 badl = _mm512_cmp_pd_mask(dl, _mm512_cvtepi32_pd(cil), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(cil, vcapl_u32, _MM_CMPINT_NLT);
                if (RF_UNLIKELY((bad0 | bads | badl) != 0)) {
                    bad = 1; break;
                }
                _mm256_store_si256((__m256i *)(b_c0 + k), ci0);
                _mm256_store_si256((__m256i *)(b_cs + k), cis);
                _mm256_store_si256((__m256i *)(b_cl + k), cil);
                _mm256_storeu_si256((__m256i *)(fu0 + c + k), ci0);
                _mm256_storeu_si256((__m256i *)(fu_s + c + k), cis);
                _mm256_storeu_si256((__m256i *)(fu_l + c + k), cil);
                vmin_s = _mm256_min_epu32(vmin_s, cis);
                vmax_s = _mm256_max_epu32(vmax_s, cis);
                vmin_l = _mm256_min_epu32(vmin_l, cil);
                vmax_l = _mm256_max_epu32(vmax_l, cil);
                __m128i s_lo = _mm256_castsi256_si128(cis);
                __m128i s_hi = _mm256_extracti128_si256(cis, 1);
                cnt_s[(uint32_t)_mm_cvtsi128_si32(s_lo)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_lo, 1)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_lo, 2)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_lo, 3)]++;
                cnt_s[(uint32_t)_mm_cvtsi128_si32(s_hi)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_hi, 1)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_hi, 2)]++;
                cnt_s[(uint32_t)_mm_extract_epi32(s_hi, 3)]++;
                __m128i l_lo = _mm256_castsi256_si128(cil);
                uint32_t cl0 = (uint32_t)_mm_cvtsi128_si32(l_lo);
                if (RF_LIKELY(_mm256_cmpeq_epi32_mask(cil, _mm256_add_epi32(_mm256_set1_epi32((int)cl0), v_ramp8)) == (__mmask8)0xFFu)) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(cnt_l + cl0));
                    _mm256_storeu_si256((__m256i *)(cnt_l + cl0), _mm256_add_epi32(vc, v_one8));
                } else {
                    __m128i l_hi = _mm256_extracti128_si256(cil, 1);
                    cnt_l[cl0]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_lo, 1)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_lo, 2)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_lo, 3)]++;
                    cnt_l[(uint32_t)_mm_cvtsi128_si32(l_hi)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_hi, 1)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_hi, 2)]++;
                    cnt_l[(uint32_t)_mm_extract_epi32(l_hi, 3)]++;
                }
            }
            if (!bad) {
                for (; k < nb; k++) {
                    double v0 = bf0[k], vs = bfs[k], vl = bfl[k];
                    double d0 = v0 - fb0, ds = vs - fb_s, dl = vl - fb_l;
                    if (v0 >= mv || vs >= mv || vl >= mv || isnan(v0) || isnan(vs) || isnan(vl)
                        || !(d0 >= 0.0 && d0 < 4294967294.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl >= 0.0 && dl < (double)span_l)) {
                        bad = 1; break;
                    }
                    uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cli = (uint32_t)dl;
                    if ((double)c0i != d0 || (double)csi != ds || (double)cli != dl) { bad = 1; break; }
                    b_c0[k] = c0i; b_cs[k] = csi; b_cl[k] = cli;
                    fu0[c + k] = c0i; fu_s[c + k] = csi; fu_l[c + k] = cli;
                    cnt_s[csi]++; cnt_l[cli]++;
                    if (csi < dmin_s) dmin_s = csi;
                    if (csi > dmax_s) dmax_s = csi;
                    if (cli < dmin_l) dmin_l = cli;
                    if (cli > dmax_l) dmax_l = cli;
                }
                int tot_dbl = nb * r, i = 0;
                __mmask8 bad_m = 0;
                for (; i + 32 <= tot_dbl; i += 32) {
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i), vmv_z, _CMP_NLT_UQ);
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 8), vmv_z, _CMP_NLT_UQ);
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 16), vmv_z, _CMP_NLT_UQ);
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 24), vmv_z, _CMP_NLT_UQ);
                }
                for (; i + 8 <= tot_dbl; i += 8) {
                    bad_m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i), vmv_z, _CMP_NLT_UQ);
                }
                for (; i < tot_dbl; i++) bad |= (bmod[i] >= mv || isnan(bmod[i]));
                bad |= (bad_m != 0);
            }
        }
        if (RF_UNLIKELY(bad)) { if (use_nt_model) _mm_sfence(); *fault_out = 1; return 0; }

        {
            double * restrict dp = gd_buf;
            const double * restrict zp = bmod;
            if (r <= 8) {
                __m512d vw0b = vzero_z, vr0b = vzero_z, vd0b = vzero_z, v20b = vzero_z;
                int k = 0;
                for (; k + 2 <= nb; k += 2, zp += 2 * r, dp += 16) {
                    __m512d za = _mm512_and_pd(_mm512_loadu_pd(zp), vmask0);
                    __m512d zb = _mm512_and_pd(_mm512_loadu_pd(zp + r), vmask0);
                    vw0  = _mm512_add_pd(vw0, za);
                    vw0b = _mm512_add_pd(vw0b, zb);
                    vr0  = _mm512_fmadd_pd(za, za, vr0);
                    vr0b = _mm512_fmadd_pd(zb, zb, vr0b);
                    __m512d da = _mm512_sub_pd(za, vc0_0);
                    __m512d db = _mm512_sub_pd(zb, vc0_0);
                    vd0  = _mm512_add_pd(vd0, da);
                    vd0b = _mm512_add_pd(vd0b, db);
                    v20  = _mm512_fmadd_pd(da, da, v20);
                    v20b = _mm512_fmadd_pd(db, db, v20b);
                    _mm512_store_pd(dp, da);
                    _mm512_store_pd(dp + 8, db);
                }
                vw0 = _mm512_add_pd(vw0, vw0b);
                vr0 = _mm512_add_pd(vr0, vr0b);
                vd0 = _mm512_add_pd(vd0, vd0b);
                v20 = _mm512_add_pd(v20, v20b);
                for (; k < nb; k++, zp += r, dp += 8) {
                    __m512d z0 = _mm512_and_pd(_mm512_loadu_pd(zp), vmask0);
                    vw0 = _mm512_add_pd(vw0, z0);
                    vr0 = _mm512_fmadd_pd(z0, z0, vr0);
                    __m512d d0 = _mm512_sub_pd(z0, vc0_0);
                    vd0 = _mm512_add_pd(vd0, d0);
                    v20 = _mm512_fmadd_pd(d0, d0, v20);
                    _mm512_store_pd(dp, d0);
                }
            } else {
                __m512d vw0b = vzero_z, vr0b = vzero_z, vd0b = vzero_z, v20b = vzero_z;
                __m256d vw1b = _mm256_setzero_pd(), vr1b = _mm256_setzero_pd(), vd1b = _mm256_setzero_pd(), v21b = _mm256_setzero_pd();
                int k = 0;
                for (; k + 2 <= nb; k += 2, zp += 2 * r, dp += 32) {
                    __m512d z0a = _mm512_loadu_pd(zp);
                    __m256d z1a = _mm256_and_pd(_mm256_loadu_pd(zp + 8), vmask1);
                    __m512d z0b = _mm512_loadu_pd(zp + r);
                    __m256d z1b = _mm256_and_pd(_mm256_loadu_pd(zp + r + 8), vmask1);
                    vw0  = _mm512_add_pd(vw0, z0a);   vw1  = _mm256_add_pd(vw1, z1a);
                    vw0b = _mm512_add_pd(vw0b, z0b);  vw1b = _mm256_add_pd(vw1b, z1b);
                    vr0  = _mm512_fmadd_pd(z0a, z0a, vr0);  vr1  = _mm256_fmadd_pd(z1a, z1a, vr1);
                    vr0b = _mm512_fmadd_pd(z0b, z0b, vr0b); vr1b = _mm256_fmadd_pd(z1b, z1b, vr1b);
                    __m512d d0a = _mm512_sub_pd(z0a, vc0_0);
                    __m256d d1a = _mm256_sub_pd(z1a, vc0_1);
                    __m512d d0b = _mm512_sub_pd(z0b, vc0_0);
                    __m256d d1b = _mm256_sub_pd(z1b, vc0_1);
                    vd0  = _mm512_add_pd(vd0, d0a);   vd1  = _mm256_add_pd(vd1, d1a);
                    vd0b = _mm512_add_pd(vd0b, d0b);  vd1b = _mm256_add_pd(vd1b, d1b);
                    v20  = _mm512_fmadd_pd(d0a, d0a, v20);  v21  = _mm256_fmadd_pd(d1a, d1a, v21);
                    v20b = _mm512_fmadd_pd(d0b, d0b, v20b); v21b = _mm256_fmadd_pd(d1b, d1b, v21b);
                    _mm512_store_pd(dp, d0a);
                    _mm256_store_pd(dp + 8, d1a);
                    _mm512_store_pd(dp + 16, d0b);
                    _mm256_store_pd(dp + 24, d1b);
                }
                vw0 = _mm512_add_pd(vw0, vw0b); vw1 = _mm256_add_pd(vw1, vw1b);
                vr0 = _mm512_add_pd(vr0, vr0b); vr1 = _mm256_add_pd(vr1, vr1b);
                vd0 = _mm512_add_pd(vd0, vd0b); vd1 = _mm256_add_pd(vd1, vd1b);
                v20 = _mm512_add_pd(v20, v20b); v21 = _mm256_add_pd(v21, v21b);
                for (; k < nb; k++, zp += r, dp += 16) {
                    __m512d z0 = _mm512_loadu_pd(zp);
                    __m256d z1 = _mm256_and_pd(_mm256_loadu_pd(zp + 8), vmask1);
                    vw0 = _mm512_add_pd(vw0, z0); vw1 = _mm256_add_pd(vw1, z1);
                    vr0 = _mm512_fmadd_pd(z0, z0, vr0); vr1 = _mm256_fmadd_pd(z1, z1, vr1);
                    __m512d d0 = _mm512_sub_pd(z0, vc0_0);
                    __m256d d1 = _mm256_sub_pd(z1, vc0_1);
                    vd0 = _mm512_add_pd(vd0, d0); vd1 = _mm256_add_pd(vd1, d1);
                    v20 = _mm512_fmadd_pd(d0, d0, v20); v21 = _mm256_fmadd_pd(d1, d1, v21);
                    _mm512_store_pd(dp, d0);
                    _mm256_store_pd(dp + 8, d1);
                }
            }
            if (want_gram) {
                rf_syrk_gd_buf_avx512(gd_buf, nb, r, gd_stride, gxx_pad);
            } else {
                const double * restrict sp = gd_buf;
                double * restrict mo = model_out + (size_t)c * (size_t)r;
                if (r == 6) {
                    int k = 0;
                    if (RF_LIKELY(use_nt_model && (((uintptr_t)mo & 15u) == 0u))) {
                        while ((((uintptr_t)mo & 63u) != 0u) && k < nb) {
                            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
                            _mm_storeu_pd(mo + 4, _mm_load_pd(sp + 4));
                            sp += 8; mo += 6; k++;
                        }
                        for (; k + 4 <= nb; k += 4, sp += 32, mo += 24) {
                            __m256d a0v = _mm256_load_pd(sp);
                            __m128d a1v = _mm_load_pd(sp + 4);
                            __m128d b0v = _mm_load_pd(sp + 8);
                            __m256d b1v = _mm256_loadu_pd(sp + 10);
                            __m256d c0v = _mm256_load_pd(sp + 16);
                            __m128d c1v = _mm_load_pd(sp + 20);
                            __m128d d0v = _mm_load_pd(sp + 24);
                            __m256d d1v = _mm256_loadu_pd(sp + 26);
                            __m256d m1v = _mm256_insertf128_pd(_mm256_castpd128_pd256(a1v), b0v, 1);
                            __m256d m4v = _mm256_insertf128_pd(_mm256_castpd128_pd256(c1v), d0v, 1);
                            _mm256_stream_pd(mo, a0v);
                            _mm256_stream_pd(mo + 4, m1v);
                            _mm256_stream_pd(mo + 8, b1v);
                            _mm256_stream_pd(mo + 12, c0v);
                            _mm256_stream_pd(mo + 16, m4v);
                            _mm256_stream_pd(mo + 20, d1v);
                        }
                    }
                    for (; k < nb; k++, sp += 8, mo += 6) {
                        _mm256_storeu_pd(mo, _mm256_load_pd(sp));
                        _mm_storeu_pd(mo + 4, _mm_load_pd(sp + 4));
                    }
                } else if (r == 11) {
                    for (int k = 0; k < nb; k++, sp += 16, mo += 11) {
                        _mm512_storeu_pd(mo, _mm512_load_pd(sp));
                        _mm_storeu_pd(mo + 8, _mm_load_pd(sp + 8));
                        mo[10] = sp[10];
                    }
                } else if (r == 4) {
                    for (int k = 0; k < nb; k++, sp += 8, mo += 4) {
                        _mm256_storeu_pd(mo, _mm256_load_pd(sp));
                    }
                } else if (r == 8) {
                    for (int k = 0; k < nb; k++, sp += 8, mo += 8) {
                        _mm512_storeu_pd(mo, _mm512_load_pd(sp));
                    }
                } else {
                    for (int k = 0; k < nb; k++, sp += gd_stride, mo += r) {
                        if (r > 8) {
                            _mm512_storeu_pd(mo, _mm512_load_pd(sp));
                            for (int j = 8; j < r; j++) mo[j] = sp[j];
                        } else {
                            _mm256_storeu_pd(mo, _mm256_load_pd(sp));
                            for (int j = 4; j < r; j++) mo[j] = sp[j];
                        }
                    }
                }
            }

            for (int k = 0; k < nb; k++) {
                uint64_t code0 = (uint64_t)b_c0[k];
                uint32_t cs = b_cs[k], cl = b_cl[k];
                if (!have_seg) {
                    have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_start_c = c;
                } else if (RF_UNLIKELY(code0 < seg_fe0)) {
                    if (use_nt_model) _mm_sfence();
                    *fault_out = 1; return 0;
                } else if (code0 > seg_fe0) {
                    if (RF_UNLIKELY(code0 > seg_fe0 + 1ULL)) non_dense0 = 1;
                    if (RF_UNLIKELY(rf_stream_3fe_finish_seg_avx512(
                        seg_start_c, seg_k, drop_singletons, want_gram, r, r_pad, c0p, ss0, ss1, seg_d, seg_cs, seg_cl,
                        b_cl + k, nb - k, fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l) != 0)) {
                        if (use_nt_model) _mm_sfence();
                        *fault_out = 1; return 0;
                    }
                    g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0;
                    ss0 = vzero_z; ss1 = _mm256_setzero_pd();
                }
                last_fe0 = code0;
                const double * restrict d_row = gd_buf + (size_t)k * (size_t)gd_stride;
                __m512d dr0 = _mm512_load_pd(d_row);
                ss0 = _mm512_add_pd(ss0, dr0);
                __m256d dr1 = _mm256_setzero_pd();
                if (r > 8) { dr1 = _mm256_load_pd(d_row + 8); ss1 = _mm256_add_pd(ss1, dr1); }
                if (seg_k < 64ULL) {
                    seg_cs[seg_k] = (uint8_t)cs;
                    seg_cl[seg_k] = cl;
                    double * restrict sd = seg_d + (size_t)seg_k * (size_t)gd_stride;
                    _mm512_store_pd(sd, dr0);
                    if (r > 8) _mm256_store_pd(sd + 8, dr1);
                } else {
                    if (RF_UNLIKELY(seg_k == 64ULL)) {
                        for (int p = 0; p < 64; p++) {
                            double * restrict rs = rhs_s + (size_t)seg_cs[p] * (size_t)r_pad;
                            double * restrict rl = rhs_l + (size_t)seg_cl[p] * (size_t)r_pad;
                            const double * restrict ddp = seg_d + (size_t)p * (size_t)gd_stride;
                            if (r <= 4) {
                                __m256d x0 = _mm256_load_pd(ddp);
                                _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), x0));
                                _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), x0));
                            } else {
                                __m512d x0 = _mm512_load_pd(ddp);
                                _mm512_storeu_pd(rs, _mm512_add_pd(_mm512_loadu_pd(rs), x0));
                                _mm512_storeu_pd(rl, _mm512_add_pd(_mm512_loadu_pd(rl), x0));
                                if (r > 8) {
                                    __m256d x1 = _mm256_load_pd(ddp + 8);
                                    _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), x1));
                                    _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), x1));
                                }
                            }
                        }
                    }
                    double * restrict rs = rhs_s + (size_t)cs * (size_t)r_pad;
                    double * restrict rl = rhs_l + (size_t)cl * (size_t)r_pad;
                    if (r <= 4) {
                        __m256d dr0_4 = _mm512_castpd512_pd256(dr0);
                        _mm256_storeu_pd(rs, _mm256_add_pd(_mm256_loadu_pd(rs), dr0_4));
                        _mm256_storeu_pd(rl, _mm256_add_pd(_mm256_loadu_pd(rl), dr0_4));
                    } else {
                        _mm512_storeu_pd(rs, _mm512_add_pd(_mm512_loadu_pd(rs), dr0));
                        _mm512_storeu_pd(rl, _mm512_add_pd(_mm512_loadu_pd(rl), dr0));
                        if (r > 8) {
                            _mm256_storeu_pd(rs + 8, _mm256_add_pd(_mm256_loadu_pd(rs + 8), dr1));
                            _mm256_storeu_pd(rl + 8, _mm256_add_pd(_mm256_loadu_pd(rl + 8), dr1));
                        }
                    }
                }
                seg_k++; c++;
            }
        }
        o_base += nb;
    }
    if (have_seg) {
        if (RF_UNLIKELY(rf_stream_3fe_finish_seg_avx512(
            seg_start_c, seg_k, drop_singletons, want_gram, r, r_pad, c0p, ss0, ss1, seg_d, seg_cs, seg_cl,
            NULL, 0, fu_s, fu_l, b1g_pad, b1sq_p, rhs_s, rhs_l) != 0)) {
            if (use_nt_model) _mm_sfence();
            *fault_out = 1; return 0;
        }
        g0++;
    }
    {
        _mm512_store_pd(w_p, vw0); _mm256_store_pd(w_p + 8, vw1);
        _mm512_store_pd(d_p, vd0); _mm256_store_pd(d_p + 8, vd1);
        _mm512_store_pd(d2_p, v20); _mm256_store_pd(d2_p + 8, v21);
        _mm512_store_pd(r2_p, vr0); _mm256_store_pd(r2_p + 8, vr1);
        for (int j = 0; j < r; j++) {
            wsum[j] = w_p[j]; sum_d[j] = d_p[j];
            sum_d2[j] = d2_p[j]; sum_raw2[j] = r2_p[j];
            b1sq[j] = b1sq_p[j];
        }
        if (want_gram) {
            for (int a = 0; a < r; a++) {
                for (int b = a; b < r; b++) {
                    g_xx[a * r + b] = gxx_pad[a * 16 + b];
                    b1_gram[a * r + b] = b1g_pad[a * 16 + b];
                }
            }
        }
    }
    {
        uint32_t ts[8], tx[8];
        _mm256_storeu_si256((__m256i *)ts, vmin_s);
        _mm256_storeu_si256((__m256i *)tx, vmax_s);
        for (int t = 0; t < 8; t++) {
            if (ts[t] < dmin_s) dmin_s = ts[t];
            if (tx[t] > dmax_s) dmax_s = tx[t];
        }
        _mm256_storeu_si256((__m256i *)ts, vmin_l);
        _mm256_storeu_si256((__m256i *)tx, vmax_l);
        for (int t = 0; t < 8; t++) {
            if (ts[t] < dmin_l) dmin_l = ts[t];
            if (tx[t] > dmax_l) dmax_l = tx[t];
        }
    }
    minmax_s[0] = dmin_s; minmax_s[1] = dmax_s;
    minmax_l[0] = dmin_l; minmax_l[1] = dmax_l;
    *n_obs_out = c; *g0_out = g0; *first_fe0_out = first_fe0; *last_fe0_out = last_fe0; *non_dense0_out = non_dense0;
    if (use_nt_model) _mm_sfence();
    return 0;
}
#endif

static RF_NOINLINE int rf_stream_ols_3fe_noblock_scalar(
    int o1, int o2,
    int fv0, double fb0, uint32_t *fu0,
    int fv_s, double fb_s, uint32_t span_s, uint32_t *fu_s,
    int fv_l, double fb_l, uint32_t span_l, uint32_t *fu_l,
    const int *bv, int r, const double *c0, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *non_dense0_out, uint32_t *cnt_s, uint32_t *cnt_l,
    uint32_t *minmax_s, uint32_t *minmax_l,
    double *sum_d, double *sum_d2, double *sum_raw2, double *wsum,
    double *g_xx, double *b1_gram, double *b1sq,
    double *rhs_s, double *rhs_l, double *model_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    const int r_pad = (r < 4) ? r : (r <= 4) ? 4 : (r <= 8) ? 8 : 12;
    const int want_gram = (model_out == NULL);
    double seg_sum[12];
    double seg_d[64 * 12];
    uint8_t seg_cs[64];
    uint32_t seg_cl[64];
    memset(seg_sum, 0, sizeof(seg_sum));

    uint32_t dmin_s = span_s, dmax_s = 0u, dmin_l = span_l, dmax_l = 0u;
    int have_seg = 0, non_dense0 = 0;
    uint64_t seg_fe0 = 0, seg_k = 0, seg_start_c = 0, g0 = 0, c = 0, first_fe0 = 0, last_fe0 = 0;
    double z[12], d_row[12];

    for (int o = o1; o <= o2; o++) {
        ST_double v0, vs, vl;
        ST_retcode rc = vdata(fv0, o, &v0); if (rc) return -(int)rc;
        rc = vdata(fv_s, o, &vs); if (rc) return -(int)rc;
        rc = vdata(fv_l, o, &vl); if (rc) return -(int)rc;
        if (v0 >= mv || vs >= mv || vl >= mv || isnan(v0) || isnan(vs) || isnan(vl)) { *fault_out = 1; return 0; }
        double d0 = v0 - fb0, ds = vs - fb_s, dl = vl - fb_l;
        if (!(d0 >= 0.0 && d0 < 4294967294.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl >= 0.0 && dl < (double)span_l)) {
            *fault_out = 1; return 0;
        }
        uint32_t code0 = (uint32_t)d0, cs = (uint32_t)ds, cl = (uint32_t)dl;
        if ((double)code0 != d0 || (double)cs != ds || (double)cl != dl) { *fault_out = 1; return 0; }
        for (int j = 0; j < r; j++) {
            rc = vdata(bv[j], o, &z[j]); if (rc) return -(int)rc;
            if (z[j] >= mv || isnan(z[j])) { *fault_out = 1; return 0; }
        }
        fu0[c] = code0; fu_s[c] = cs; fu_l[c] = cl;
        cnt_s[cs]++; cnt_l[cl]++;
        if (cs < dmin_s) dmin_s = cs;
        if (cs > dmax_s) dmax_s = cs;
        if (cl < dmin_l) dmin_l = cl;
        if (cl > dmax_l) dmax_l = cl;

        if (!have_seg) {
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_start_c = c;
        } else if ((uint64_t)code0 < seg_fe0) {
            *fault_out = 1; return 0;
        } else if ((uint64_t)code0 > seg_fe0) {
            if ((uint64_t)code0 > seg_fe0 + 1ULL) non_dense0 = 1;
            if (rf_stream_3fe_finish_seg(seg_start_c, seg_k, drop_singletons, want_gram, r, r_pad, c0, seg_sum, seg_d, seg_cs, seg_cl, fu_s, fu_l, b1_gram, b1sq, rhs_s, rhs_l) != 0) {
                *fault_out = 1; return 0;
            }
            g0++; seg_fe0 = code0; seg_start_c = c; seg_k = 0; memset(seg_sum, 0, sizeof(seg_sum));
        }
        last_fe0 = code0;
        for (int j = 0; j < r; j++) {
            double zv = z[j];
            double dv = zv - c0[j];
            d_row[j] = dv;
            wsum[j] += zv; sum_d[j] += dv; sum_d2[j] += dv * dv; sum_raw2[j] += zv * zv; seg_sum[j] += dv;
        }
        if (RF_UNLIKELY(model_out != NULL)) {
            double *mo = model_out + (size_t)c * (size_t)r;
            for (int j = 0; j < r; j++) mo[j] = d_row[j];
        }
        if (want_gram) {
            for (int a = 0; a < r; a++) {
                double da = d_row[a];
                double *gr = g_xx + (size_t)a * (size_t)r;
                for (int b = a; b < r; b++) gr[b] += da * d_row[b];
            }
        }
        if (seg_k < 64ULL) {
            seg_cs[seg_k] = (uint8_t)cs;
            seg_cl[seg_k] = cl;
            for (int j = 0; j < r; j++) seg_d[(size_t)seg_k * 12u + (size_t)j] = d_row[j];
        } else {
            if (seg_k == 64ULL) {
                for (int p = 0; p < 64; p++) {
                    double *rs = rhs_s + (size_t)seg_cs[p] * (size_t)r_pad;
                    double *rl = rhs_l + (size_t)seg_cl[p] * (size_t)r_pad;
                    const double *dp = seg_d + (size_t)p * 12u;
                    for (int j = 0; j < r; j++) { rs[j] += dp[j]; rl[j] += dp[j]; }
                }
            }
            double *rs = rhs_s + (size_t)cs * (size_t)r_pad;
            double *rl = rhs_l + (size_t)cl * (size_t)r_pad;
            for (int j = 0; j < r; j++) { rs[j] += d_row[j]; rl[j] += d_row[j]; }
        }
        seg_k++; c++;
    }
    if (have_seg) {
        if (rf_stream_3fe_finish_seg(seg_start_c, seg_k, drop_singletons, want_gram, r, r_pad, c0, seg_sum, seg_d, seg_cs, seg_cl, fu_s, fu_l, b1_gram, b1sq, rhs_s, rhs_l) != 0) {
            *fault_out = 1; return 0;
        }
        g0++;
    }
    minmax_s[0] = dmin_s; minmax_s[1] = dmax_s;
    minmax_l[0] = dmin_l; minmax_l[1] = dmax_l;
    *n_obs_out = c; *g0_out = g0; *first_fe0_out = first_fe0; *last_fe0_out = last_fe0; *non_dense0_out = non_dense0;
    return 0;
}

RF_HIDDEN int rf_stream_ols_3fe_noblock(
    int o1, int o2,
    int fv0, double fb0, uint32_t *fu0,
    int fv_s, double fb_s, uint32_t span_s, uint32_t *fu_s,
    int fv_l, double fb_l, uint32_t span_l, uint32_t *fu_l,
    const int *bv, int r, const double *c0, int drop_singletons,
    uint64_t *n_obs_out, uint64_t *g0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *non_dense0_out, uint32_t *cnt_s, uint32_t *cnt_l,
    uint32_t *minmax_s, uint32_t *minmax_l,
    double *sum_d, double *sum_d2, double *sum_raw2, double *wsum,
    double *g_xx, double *b1_gram, double *b1sq,
    double *rhs_s, double *rhs_l, double *model_out, uint64_t *fault_out
) {
    if (r <= 0 || r > 12 || span_s == 0u || span_s > 64u || span_l == 0u || span_l > 131072u) return -198;
    *fault_out = 0; *n_obs_out = 0; *g0_out = 0; *first_fe0_out = 0; *last_fe0_out = 0; *non_dense0_out = 0;
    minmax_s[0] = span_s; minmax_s[1] = 0u;
    minmax_l[0] = span_l; minmax_l[1] = 0u;
    if (o2 < o1) return 0;
#if RF_HAVE_X86_AVX2
    if (r == 2) {
        if (rf_has_avx512()) {
            return rf_stream_ols_3fe_noblock_r2_avx512(
                o1, o2, fv0, fb0, fu0, fv_s, fb_s, span_s, fu_s, fv_l, fb_l, span_l, fu_l,
                bv, c0, drop_singletons, n_obs_out, g0_out, first_fe0_out, last_fe0_out, non_dense0_out,
                cnt_s, cnt_l, minmax_s, minmax_l, sum_d, sum_d2, sum_raw2, wsum, g_xx, b1_gram, b1sq, rhs_s, rhs_l, model_out, fault_out
            );
        }
        if (rf_has_avx2()) {
            return rf_stream_ols_3fe_noblock_r2_avx2(
                o1, o2, fv0, fb0, fu0, fv_s, fb_s, span_s, fu_s, fv_l, fb_l, span_l, fu_l,
                bv, c0, drop_singletons, n_obs_out, g0_out, first_fe0_out, last_fe0_out, non_dense0_out,
                cnt_s, cnt_l, minmax_s, minmax_l, sum_d, sum_d2, sum_raw2, wsum, g_xx, b1_gram, b1sq, rhs_s, rhs_l, model_out, fault_out
            );
        }
    }
    if (r >= 4 && rf_has_avx512()) {
        return rf_stream_ols_3fe_noblock_avx512(
            o1, o2, fv0, fb0, fu0, fv_s, fb_s, span_s, fu_s, fv_l, fb_l, span_l, fu_l,
            bv, r, c0, drop_singletons, n_obs_out, g0_out, first_fe0_out, last_fe0_out, non_dense0_out,
            cnt_s, cnt_l, minmax_s, minmax_l, sum_d, sum_d2, sum_raw2, wsum, g_xx, b1_gram, b1sq, rhs_s, rhs_l, model_out, fault_out
        );
    }
    if (rf_has_avx2()) {
        return rf_stream_ols_3fe_noblock_avx2(
            o1, o2, fv0, fb0, fu0, fv_s, fb_s, span_s, fu_s, fv_l, fb_l, span_l, fu_l,
            bv, r, c0, drop_singletons, n_obs_out, g0_out, first_fe0_out, last_fe0_out, non_dense0_out,
            cnt_s, cnt_l, minmax_s, minmax_l, sum_d, sum_d2, sum_raw2, wsum, g_xx, b1_gram, b1sq, rhs_s, rhs_l, model_out, fault_out
        );
    }
#endif
    return rf_stream_ols_3fe_noblock_scalar(
        o1, o2, fv0, fb0, fu0, fv_s, fb_s, span_s, fu_s, fv_l, fb_l, span_l, fu_l,
        bv, r, c0, drop_singletons, n_obs_out, g0_out, first_fe0_out, last_fe0_out, non_dense0_out,
        cnt_s, cnt_l, minmax_s, minmax_l, sum_d, sum_d2, sum_raw2, wsum, g_xx, b1_gram, b1sq, rhs_s, rhs_l, model_out, fault_out
    );
}

/* Fast 256-segment mover-stayer and run probe on sorted fv0 before reading full dataset. */
#define RF_PROBE_UPD_CAP(val, fb, mv, caps_ok, maxv) do { \
    double _v = (val); \
    if (RF_UNLIKELY(_v >= (mv) || isnan(_v) || _v != trunc(_v))) { \
        (caps_ok) = 0; \
    } else { \
        double _d = _v - (fb); \
        if (RF_UNLIKELY(!(_d >= 0.0 && _d < 2147483647.0))) { \
            (caps_ok) = 0; \
        } else { \
            uint32_t _u = (uint32_t)_d; \
            if (RF_UNLIKELY((double)_u != _d)) { (caps_ok) = 0; } \
            else if (_u > (maxv)) { (maxv) = _u; } \
        } \
    } \
} while (0)

RF_HIDDEN int rf_probe_akm_panel(
    int o1, int o2,
    int fv0, int fv_s, int fv_l1, int fv_l2,
    double fb_s, double fb_l1, double fb_l2,
    int *probed_out, int *same_out, int *tot_rows_out, int *tot_runs_out,
    uint32_t *max_s_out, uint32_t *max_l1_out, uint32_t *max_l2_out, int *caps_ok_out,
    int *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    *probed_out = 0;
    *same_out = 0;
    *tot_rows_out = 0;
    *tot_runs_out = 0;
    *max_s_out = 0u;
    *max_l1_out = 0u;
    *max_l2_out = 0u;
    *caps_ok_out = 0;
    *fault_out = 0;
    if (o2 < o1) return 0;
    long long total = (long long)o2 - (long long)o1 + 1LL;
    const int NSAMP = 256;
    int probed = 0;
    int same = 0;
    int tot_rows = 0;
    int tot_runs = 0;
    uint32_t max_s = 0u;
    uint32_t max_l1 = 0u;
    uint32_t max_l2 = 0u;
    int caps_ok = (fv_s > 0) ? 1 : 0;
    for (int i = 0; i < NSAMP; i++) {
        int pos = o1 + (int)(((long long)i * total) / (long long)NSAMP);
        if (pos > o2) break;
        ST_double v0;
        ST_retcode rc = vdata(fv0, pos, &v0);
        if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        if (RF_UNLIKELY(v0 >= mv || isnan(v0))) { *fault_out = 1; return 0; }
        if (i > 0) {
            int adv = 0;
            pos++;
            while (pos <= o2 && adv < 128) {
                ST_double vn;
                rc = vdata(fv0, pos, &vn);
                if (RF_UNLIKELY(rc != 0)) return -(int)rc;
                if (RF_UNLIKELY(vn >= mv || isnan(vn) || vn < v0)) { *fault_out = 1; return 0; }
                if (vn > v0) break;
                pos++;
                adv++;
            }
            if (pos > o2 || adv == 128) continue;
        }
        ST_double cur0, s_0 = 0.0, l1_0, l2_0 = 0.0;
        rc = vdata(fv0, pos, &cur0); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        if (RF_UNLIKELY(cur0 >= mv || isnan(cur0))) { *fault_out = 1; return 0; }
        if (fv_s > 0) {
            rc = vdata(fv_s, pos, &s_0); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            RF_PROBE_UPD_CAP(s_0, fb_s, mv, caps_ok, max_s);
        }
        rc = vdata(fv_l1, pos, &l1_0); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        if (RF_UNLIKELY(l1_0 >= mv || isnan(l1_0))) { *fault_out = 1; return 0; }
        RF_PROBE_UPD_CAP(l1_0, fb_l1, mv, caps_ok, max_l1);
        if (fv_l2 > 0) {
            rc = vdata(fv_l2, pos, &l2_0); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            if (RF_UNLIKELY(l2_0 >= mv || isnan(l2_0))) { *fault_out = 1; return 0; }
            RF_PROBE_UPD_CAP(l2_0, fb_l2, mv, caps_ok, max_l2);
        }
        int all_same = 1;
        int len = 1;
        int runs_l1 = 1;
        ST_double prev_l1 = l1_0;
        int cur = pos + 1;
        while (len < 256 && cur <= o2) {
            ST_double cv0;
            rc = vdata(fv0, cur, &cv0); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            if (RF_UNLIKELY(cv0 >= mv || isnan(cv0) || cv0 < cur0)) { *fault_out = 1; return 0; }
            if (cv0 > cur0) break;
            if (fv_s > 0) {
                ST_double cs;
                rc = vdata(fv_s, cur, &cs); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
                RF_PROBE_UPD_CAP(cs, fb_s, mv, caps_ok, max_s);
            }
            ST_double cl1;
            rc = vdata(fv_l1, cur, &cl1); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            if (RF_UNLIKELY(cl1 >= mv || isnan(cl1))) { *fault_out = 1; return 0; }
            RF_PROBE_UPD_CAP(cl1, fb_l1, mv, caps_ok, max_l1);
            if (cl1 != l1_0) all_same = 0;
            if (cl1 != prev_l1) { runs_l1++; prev_l1 = cl1; }
            if (fv_l2 > 0) {
                ST_double cl2;
                rc = vdata(fv_l2, cur, &cl2); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
                if (RF_UNLIKELY(cl2 >= mv || isnan(cl2))) { *fault_out = 1; return 0; }
                RF_PROBE_UPD_CAP(cl2, fb_l2, mv, caps_ok, max_l2);
                if (cl2 != l2_0) all_same = 0;
            }
            len++;
            cur++;
        }
        if (len >= 2) {
            probed++;
            if (all_same) same++;
            tot_rows += len;
            tot_runs += runs_l1;
        }
    }
    *probed_out = probed;
    *same_out = same;
    *tot_rows_out = tot_rows;
    *tot_runs_out = tot_runs;
    *max_s_out = max_s;
    *max_l1_out = max_l1;
    *max_l2_out = max_l2;
    *caps_ok_out = caps_ok;
    return 0;
}
#undef RF_PROBE_UPD_CAP

#define RF_CX_UPD(arr, idx, gval) do { \
    uint32_t _u = (uint32_t)(idx); \
    (arr)[_u] = ((arr)[_u] + 1ULL) ^ ((uint64_t)(uint32_t)(gval) << 32); \
} while (0)

#define RF_CX_UPD_SH(arr, idx, gsh) do { \
    uint32_t _u = (uint32_t)(idx); \
    (arr)[_u] = ((arr)[_u] + 1ULL) ^ (gsh); \
} while (0)

#if RF_HAVE_X86_AVX2
#define RF_CX_UPD4_AVX2_SH(arr, v, g0_sh) do { \
    __m128i _v = (v); \
    uint32_t _u0 = (uint32_t)_mm_cvtsi128_si32(_v); \
    uint64_t *_arr = (arr); \
    uint64_t _g0 = (g0_sh); \
    const uint64_t _gs = (1ULL << 32); \
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(_v, _mm_set1_epi32((int)_u0))) == 0xFFFF) { \
        uint64_t _x4 = _g0 ^ (_g0 + _gs) ^ (_g0 + (2ULL << 32)) ^ (_g0 + (3ULL << 32)); \
        _arr[_u0] = (_arr[_u0] + 4ULL) ^ _x4; \
    } else { \
        uint64_t _q0 = (uint64_t)_mm_cvtsi128_si64(_v); \
        uint64_t _q1 = (uint64_t)_mm_extract_epi64(_v, 1); \
        uint64_t _g = _g0; \
        RF_CX_UPD_SH(_arr, _q0, _g); _g += _gs; \
        RF_CX_UPD_SH(_arr, _q0 >> 32, _g); _g += _gs; \
        RF_CX_UPD_SH(_arr, _q1, _g); _g += _gs; \
        RF_CX_UPD_SH(_arr, _q1 >> 32, _g); \
    } \
} while (0)
#define RF_CX_UPD8_AVX512_SH(arr, v, g0_sh) do { \
    __m256i _v = (v); \
    __m128i _lo = _mm256_castsi256_si128(_v); \
    uint32_t _u0 = (uint32_t)_mm_cvtsi128_si32(_lo); \
    __mmask8 _m8 = _mm256_cmpeq_epi32_mask(_v, _mm256_set1_epi32((int)_u0)); \
    uint64_t *_arr = (arr); \
    uint64_t _g0 = (g0_sh); \
    const uint64_t _gs = (1ULL << 32); \
    if (_m8 == (__mmask8)0xFFu) { \
        uint64_t _g4 = _g0 + (4ULL << 32); \
        uint64_t _x8 = _g0 ^ (_g0 + _gs) ^ (_g0 + (2ULL << 32)) ^ (_g0 + (3ULL << 32)) \
                     ^ _g4 ^ (_g4 + _gs) ^ (_g4 + (2ULL << 32)) ^ (_g4 + (3ULL << 32)); \
        _arr[_u0] = (_arr[_u0] + 8ULL) ^ _x8; \
    } else { \
        if ((_m8 & (__mmask8)0x0Fu) == (__mmask8)0x0Fu) { \
            uint64_t _x4 = _g0 ^ (_g0 + _gs) ^ (_g0 + (2ULL << 32)) ^ (_g0 + (3ULL << 32)); \
            _arr[_u0] = (_arr[_u0] + 4ULL) ^ _x4; \
        } else { \
            uint64_t _q0 = (uint64_t)_mm_cvtsi128_si64(_lo); \
            uint64_t _q1 = (uint64_t)_mm_extract_epi64(_lo, 1); \
            uint64_t _g = _g0; \
            RF_CX_UPD_SH(_arr, _q0, _g); _g += _gs; \
            RF_CX_UPD_SH(_arr, _q0 >> 32, _g); _g += _gs; \
            RF_CX_UPD_SH(_arr, _q1, _g); _g += _gs; \
            RF_CX_UPD_SH(_arr, _q1 >> 32, _g); \
        } \
        __m128i _hi = _mm256_extracti128_si256(_v, 1); \
        uint32_t _u4 = (uint32_t)_mm_cvtsi128_si32(_hi); \
        uint64_t _g4 = _g0 + (4ULL << 32); \
        if (_mm_cmpeq_epi32_mask(_hi, _mm_set1_epi32((int)_u4)) == (__mmask8)0x0Fu) { \
            uint64_t _x4 = _g4 ^ (_g4 + _gs) ^ (_g4 + (2ULL << 32)) ^ (_g4 + (3ULL << 32)); \
            _arr[_u4] = (_arr[_u4] + 4ULL) ^ _x4; \
        } else { \
            uint64_t _q2 = (uint64_t)_mm_cvtsi128_si64(_hi); \
            uint64_t _q3 = (uint64_t)_mm_extract_epi64(_hi, 1); \
            uint64_t _g = _g4; \
            RF_CX_UPD_SH(_arr, _q2, _g); _g += _gs; \
            RF_CX_UPD_SH(_arr, _q2 >> 32, _g); _g += _gs; \
            RF_CX_UPD_SH(_arr, _q3, _g); _g += _gs; \
            RF_CX_UPD_SH(_arr, _q3 >> 32, _g); \
        } \
    } \
} while (0)
#endif

#if RF_HAVE_X86_AVX2
static RF_NOINLINE __attribute__((target("avx512f,avx512dq,avx512vl,avx2,fma"))) int rf_read_panel_raw_avx512(
    int o1, int o2,
    int fv0, double fb0, uint32_t *seg_off_out,
    int fv_s, double fb_s, uint32_t span_s, uint8_t *fu_s,
    int fv_l1, double fb_l1, uint32_t span_l1, uint32_t *fu_l1,
    int fv_l2, double fb_l2, uint32_t span_l2, uint32_t *fu_l2,
    const int *bv_in, int r, double *model_out,
    uint32_t row_base, uint64_t *cx_s, uint64_t *cx_l1, uint64_t *cx_l2,
    uint64_t *n_seg0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *has_sing0_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int bv[4] = {0, 0, 0, 0};
    for (int j = 0; j < r; j++) bv[j] = bv_in[j];

    RF_ALIGN64 double bf0[64], bfs[64], bfl1[64], bfl2[64];

    int have_seg = 0, has_sing0 = 0;
    uint32_t seg_fe0_32 = 0u;
    uint64_t seg_fe0 = 0, last_seg_start = 0, n_seg0 = 0, c = 0, first_fe0 = 0, last_fe0 = 0;
    const int has_l2 = (fv_l2 > 0);

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        double *bmod = model_out + (size_t)c * (size_t)r;
        ST_retcode err_rc = 0;
        if (!has_l2 && r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else if (has_l2 && r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                err_rc |= vdata(fv_l2, o, &bfl2[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else if (!has_l2) {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        } else {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                err_rc |= vdata(fv_l2, o, &bfl2[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_s, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_l1, o, &tmp); if (rc) return -(int)rc;
                if (has_l2) { rc = vdata(fv_l2, o, &tmp); if (rc) return -(int)rc; }
                for (int j = 0; j < r; j++) { rc = vdata(bv[j], o, &tmp); if (rc) return -(int)rc; }
            }
            return -198;
        }
        int bad = 0;
        {
            const __m512d vmv = _mm512_set1_pd(mv);
            const __m512d vfb0 = _mm512_set1_pd(fb0);
            const __m512d vfbs = _mm512_set1_pd(fb_s);
            const __m512d vfbl1 = _mm512_set1_pd(fb_l1);
            const __m512d vfbl2 = _mm512_set1_pd(fb_l2);
            const __m256i vcap0_u32 = _mm256_set1_epi32(2147483647);
            const uint32_t caps_u32 = (span_s > 2147483648u) ? 2147483648u : span_s;
            const uint32_t capl1_u32 = (span_l1 > 2147483648u) ? 2147483648u : span_l1;
            const uint32_t capl2_u32 = (span_l2 > 2147483648u) ? 2147483648u : span_l2;
            const __m256i vcaps_u32 = _mm256_set1_epi32((int)caps_u32);
            const __m256i vcapl1_u32 = _mm256_set1_epi32((int)capl1_u32);
            const __m256i vcapl2_u32 = _mm256_set1_epi32((int)capl2_u32);
            const __m256i shuf_prev = _mm256_setr_epi32(8, 0, 1, 2, 3, 4, 5, 6);
            __mmask8 bad_mv = 0;
            int k = 0;
            uint64_t g0_sh = (uint64_t)(row_base + (uint32_t)c) << 32;
            const uint64_t g_step = 1ULL << 32;
            for (; k + 8 <= nb; k += 8, g0_sh += (8ULL << 32)) {
                __m512d v0 = _mm512_load_pd(&bf0[k]);
                __m512d vs = _mm512_load_pd(&bfs[k]);
                __m512d vl1 = _mm512_load_pd(&bfl1[k]);

                __m512d d0 = _mm512_sub_pd(v0, vfb0);
                __m256i ci0 = _mm512_cvttpd_epi32(d0);
                __mmask8 bad0 = _mm512_cmp_pd_mask(d0, _mm512_cvtepi32_pd(ci0), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(ci0, vcap0_u32, _MM_CMPINT_NLT);

                __m512d ds = _mm512_sub_pd(vs, vfbs);
                __m256i cis = _mm512_cvttpd_epi32(ds);
                __mmask8 bads = _mm512_cmp_pd_mask(ds, _mm512_cvtepi32_pd(cis), _CMP_NEQ_UQ)
                              | _mm256_cmp_epu32_mask(cis, vcaps_u32, _MM_CMPINT_NLT);

                __m512d dl1 = _mm512_sub_pd(vl1, vfbl1);
                __m256i cil1 = _mm512_cvttpd_epi32(dl1);
                __mmask8 badl1 = _mm512_cmp_pd_mask(dl1, _mm512_cvtepi32_pd(cil1), _CMP_NEQ_UQ)
                               | _mm256_cmp_epu32_mask(cil1, vcapl1_u32, _MM_CMPINT_NLT);

                if (!has_l2) {
                    if (RF_UNLIKELY((bad0 | bads | badl1) != 0)) { bad = 1; break; }
                } else {
                    __m512d vl2 = _mm512_load_pd(&bfl2[k]);
                    __m512d dl2 = _mm512_sub_pd(vl2, vfbl2);
                    __m256i cil2 = _mm512_cvttpd_epi32(dl2);
                    __mmask8 badl2 = _mm512_cmp_pd_mask(dl2, _mm512_cvtepi32_pd(cil2), _CMP_NEQ_UQ)
                                   | _mm256_cmp_epu32_mask(cil2, vcapl2_u32, _MM_CMPINT_NLT);
                    if (RF_UNLIKELY((bad0 | bads | badl1 | badl2) != 0)) { bad = 1; break; }
                    _mm256_storeu_si256((__m256i *)(fu_l2 + c + k), cil2);
                    RF_CX_UPD8_AVX512_SH(cx_l2, cil2, g0_sh);
                }

                _mm256_storeu_si256((__m256i *)(fu_l1 + c + k), cil1);
                __m128i p8 = _mm256_cvtepi32_epi8(cis);
                _mm_storel_epi64((__m128i *)(fu_s + c + k), p8);
                uint64_t s8 = (uint64_t)_mm_cvtsi128_si64(p8);
                uint64_t gs = g0_sh;
                RF_CX_UPD_SH(cx_s, s8 & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, (s8 >> 8) & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, (s8 >> 16) & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, (s8 >> 24) & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, (s8 >> 32) & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, (s8 >> 40) & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, (s8 >> 48) & 0xFFu, gs); gs += g_step;
                RF_CX_UPD_SH(cx_s, s8 >> 56, gs);

                RF_CX_UPD8_AVX512_SH(cx_l1, cil1, g0_sh);

                if (RF_LIKELY(have_seg)) {
                    __m256i prev_ci0 = _mm256_permutex2var_epi32(ci0, shuf_prev, _mm256_set1_epi32((int)seg_fe0_32));
                    if (RF_UNLIKELY(_mm256_cmp_epu32_mask(prev_ci0, ci0, _MM_CMPINT_NLE) != 0)) {
                        *fault_out = 1; return 0;
                    }
                    __mmask8 gt_m = _mm256_cmp_epu32_mask(ci0, prev_ci0, _MM_CMPINT_NLE);
                    if (gt_m != 0) {
                        uint32_t m = (uint32_t)gt_m;
                        uint64_t base_pos = c + (uint64_t)k;
                        while (m != 0u) {
                            int j = __builtin_ctz(m);
                            m &= m - 1u;
                            uint64_t pos = base_pos + (uint64_t)j;
                            if (pos - last_seg_start == 1ULL) has_sing0 = 1;
                            seg_off_out[n_seg0++] = (uint32_t)pos;
                            last_seg_start = pos;
                        }
                        seg_fe0_32 = (uint32_t)_mm256_extract_epi32(ci0, 7);
                        seg_fe0 = (uint64_t)seg_fe0_32;
                        last_fe0 = seg_fe0;
                    }
                } else {
                    RF_ALIGN32 uint32_t u0[8];
                    _mm256_store_si256((__m256i *)u0, ci0);
                    for (int j = 0; j < 8; j++) {
                        uint64_t code0 = (uint64_t)u0[j];
                        if (RF_UNLIKELY(!have_seg)) {
                            have_seg = 1;
                            first_fe0 = code0;
                            seg_fe0 = code0;
                            seg_fe0_32 = u0[j];
                            last_seg_start = c + (uint64_t)k + (uint64_t)j;
                            seg_off_out[0] = (uint32_t)last_seg_start;
                            n_seg0 = 1ULL;
                        } else if (RF_UNLIKELY(code0 < seg_fe0)) {
                            *fault_out = 1; return 0;
                        } else if (code0 > seg_fe0) {
                            uint64_t pos = c + (uint64_t)k + (uint64_t)j;
                            if (pos - last_seg_start == 1ULL) has_sing0 = 1;
                            seg_fe0 = code0;
                            seg_fe0_32 = u0[j];
                            last_seg_start = pos;
                            seg_off_out[n_seg0++] = (uint32_t)pos;
                        }
                        last_fe0 = code0;
                    }
                }
            }
            if (!bad) {
                for (; k < nb; k++) {
                    double v0 = bf0[k], vs = bfs[k], vl1 = bfl1[k];
                    double d0 = v0 - fb0, ds = vs - fb_s, dl1 = vl1 - fb_l1;
                    if (v0 >= mv || vs >= mv || vl1 >= mv || isnan(v0) || isnan(vs) || isnan(vl1)
                        || !(d0 >= 0.0 && d0 < 2147483647.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl1 >= 0.0 && dl1 < (double)span_l1)) {
                        bad = 1; break;
                    }
                    uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cl1i = (uint32_t)dl1;
                    if ((double)c0i != d0 || (double)csi != ds || (double)cl1i != dl1) { bad = 1; break; }
                    uint32_t gi = row_base + (uint32_t)(c + (uint64_t)k);
                    fu_s[c + k] = (uint8_t)csi; fu_l1[c + k] = cl1i;
                    RF_CX_UPD(cx_s, csi, gi);
                    RF_CX_UPD(cx_l1, cl1i, gi);
                    if (has_l2) {
                        double vl2 = bfl2[k];
                        double dl2 = vl2 - fb_l2;
                        if (vl2 >= mv || isnan(vl2) || !(dl2 >= 0.0 && dl2 < (double)span_l2)) { bad = 1; break; }
                        uint32_t cl2i = (uint32_t)dl2;
                        if ((double)cl2i != dl2) { bad = 1; break; }
                        fu_l2[c + k] = cl2i;
                        RF_CX_UPD(cx_l2, cl2i, gi);
                    }
                    uint64_t code0 = (uint64_t)c0i;
                    if (RF_UNLIKELY(!have_seg)) {
                        have_seg = 1;
                        first_fe0 = code0;
                        seg_fe0 = code0;
                        seg_fe0_32 = c0i;
                        last_seg_start = c + (uint64_t)k;
                        seg_off_out[0] = (uint32_t)last_seg_start;
                        n_seg0 = 1ULL;
                    } else if (RF_UNLIKELY(code0 < seg_fe0)) {
                        *fault_out = 1; return 0;
                    } else if (code0 > seg_fe0) {
                        uint64_t pos = c + (uint64_t)k;
                        if (pos - last_seg_start == 1ULL) has_sing0 = 1;
                        seg_fe0 = code0;
                        seg_fe0_32 = c0i;
                        last_seg_start = pos;
                        seg_off_out[n_seg0++] = (uint32_t)pos;
                    }
                    last_fe0 = code0;
                }
                int tot_dbl = nb * r, i = 0;
                __mmask8 bm0 = 0, bm1 = 0, bm2 = 0, bm3 = 0;
                for (; i + 32 <= tot_dbl; i += 32) {
                    bm0 |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ);
                    bm1 |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 8), vmv, _CMP_NLT_UQ);
                    bm2 |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 16), vmv, _CMP_NLT_UQ);
                    bm3 |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i + 24), vmv, _CMP_NLT_UQ);
                }
                bad_mv |= (bm0 | bm1 | bm2 | bm3);
                for (; i + 8 <= tot_dbl; i += 8) {
                    bad_mv |= _mm512_cmp_pd_mask(_mm512_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ);
                }
                for (; i < tot_dbl; i++) bad |= (bmod[i] >= mv || isnan(bmod[i]));
                bad |= (bad_mv != 0);
            }
        }
        if (RF_UNLIKELY(bad)) { *fault_out = 1; return 0; }
        c += (uint64_t)nb;
        o_base += nb;
    }
    if (have_seg && (c - last_seg_start) == 1ULL) has_sing0 = 1;
    *n_seg0_out = n_seg0;
    *first_fe0_out = first_fe0;
    *last_fe0_out = last_fe0;
    *has_sing0_out = has_sing0;
    return 0;
}

typedef struct {
    int have_seg;
    int has_sing0;
    uint32_t seg_fe0_32;
    uint64_t seg_fe0;
    uint64_t seg_len;
    uint64_t n_seg0;
    uint64_t c;
    uint64_t first_fe0;
    uint64_t last_fe0;
} rf_panel_raw_state_t;

/* Out-of-line AVX2 panel block decoder for 3-FE (has_l2 == 0) and 4-FE (has_l2 == 1).
 * Eliminates all YMM spills across SF_vdata calls in rf_read_panel_raw_avx2 and removes
 * the per-4-row `if (!has_l2)` branch. */
#define RF_PANEL_BLOCK_AVX2_BODY(HAS_L2) do { \
    const __m256d vmv = _mm256_set1_pd(mv); \
    const __m256d vzero = _mm256_setzero_pd(); \
    const __m256d vfb0 = _mm256_set1_pd(fb0); \
    const __m256d vfbs = _mm256_set1_pd(fb_s); \
    const __m256d vfbl1 = _mm256_set1_pd(fb_l1); \
    const __m256d vmax_i32 = _mm256_set1_pd(2147483647.0); \
    const __m256d vcaps = _mm256_set1_pd((double)span_s); \
    const __m256d vcapl1 = _mm256_set1_pd((double)span_l1); \
    const __m256d vfbl2 = (HAS_L2) ? _mm256_set1_pd(fb_l2) : vzero; \
    const __m256d vcapl2 = (HAS_L2) ? _mm256_set1_pd((double)span_l2) : vzero; \
    int have_seg = st->have_seg, has_sing0 = st->has_sing0; \
    uint32_t seg_fe0_32 = st->seg_fe0_32; \
    uint64_t seg_fe0 = st->seg_fe0, seg_len = st->seg_len, n_seg0 = st->n_seg0; \
    uint64_t c = st->c, first_fe0 = st->first_fe0, last_fe0 = st->last_fe0; \
    __m256d macc = vzero; \
    int k = 0; \
    uint64_t g0_sh = (uint64_t)(row_base + (uint32_t)c) << 32; \
    const uint64_t g_step = 1ULL << 32; \
    for (; k + 4 <= nb; k += 4, g0_sh += (4ULL << 32)) { \
        __m256d v0 = _mm256_load_pd(&bf0[k]); \
        __m256d vs = _mm256_load_pd(&bfs[k]); \
        __m256d vl1 = _mm256_load_pd(&bfl1[k]); \
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(v0, vmv, _CMP_NLT_UQ)); \
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(vs, vmv, _CMP_NLT_UQ)); \
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(vl1, vmv, _CMP_NLT_UQ)); \
        __m256d d0 = _mm256_sub_pd(v0, vfb0); \
        __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(d0, vzero, _CMP_GE_OQ), _mm256_cmp_pd(d0, vmax_i32, _CMP_LT_OQ)); \
        __m128i ci0 = _mm256_cvttpd_epi32(d0); \
        ok0 = _mm256_and_pd(ok0, _mm256_cmp_pd(d0, _mm256_cvtepi32_pd(ci0), _CMP_EQ_OQ)); \
        __m256d ds = _mm256_sub_pd(vs, vfbs); \
        __m256d oks = _mm256_and_pd(_mm256_cmp_pd(ds, vzero, _CMP_GE_OQ), _mm256_cmp_pd(ds, vcaps, _CMP_LT_OQ)); \
        __m128i cis = _mm256_cvttpd_epi32(ds); \
        oks = _mm256_and_pd(oks, _mm256_cmp_pd(ds, _mm256_cvtepi32_pd(cis), _CMP_EQ_OQ)); \
        __m256d dl1 = _mm256_sub_pd(vl1, vfbl1); \
        __m256d okl1 = _mm256_and_pd(_mm256_cmp_pd(dl1, vzero, _CMP_GE_OQ), _mm256_cmp_pd(dl1, vcapl1, _CMP_LT_OQ)); \
        __m128i cil1 = _mm256_cvttpd_epi32(dl1); \
        okl1 = _mm256_and_pd(okl1, _mm256_cmp_pd(dl1, _mm256_cvtepi32_pd(cil1), _CMP_EQ_OQ)); \
        if (HAS_L2) { \
            __m256d vl2 = _mm256_load_pd(&bfl2[k]); \
            macc = _mm256_or_pd(macc, _mm256_cmp_pd(vl2, vmv, _CMP_NLT_UQ)); \
            __m256d dl2 = _mm256_sub_pd(vl2, vfbl2); \
            __m256d okl2 = _mm256_and_pd(_mm256_cmp_pd(dl2, vzero, _CMP_GE_OQ), _mm256_cmp_pd(dl2, vcapl2, _CMP_LT_OQ)); \
            __m128i cil2 = _mm256_cvttpd_epi32(dl2); \
            okl2 = _mm256_and_pd(okl2, _mm256_cmp_pd(dl2, _mm256_cvtepi32_pd(cil2), _CMP_EQ_OQ)); \
            __m256d ok_all = _mm256_and_pd(_mm256_and_pd(ok0, oks), _mm256_and_pd(okl1, okl2)); \
            if (RF_UNLIKELY(_mm256_movemask_pd(ok_all) != 0xF)) return 1; \
            _mm_storeu_si128((__m128i *)(fu_l2 + c + k), cil2); \
            RF_CX_UPD4_AVX2_SH(cx_l2, cil2, g0_sh); \
        } else { \
            __m256d ok_all = _mm256_and_pd(_mm256_and_pd(ok0, oks), okl1); \
            if (RF_UNLIKELY(_mm256_movemask_pd(ok_all) != 0xF)) return 1; \
        } \
        _mm_storeu_si128((__m128i *)(fu_l1 + c + k), cil1); \
        __m128i p16 = _mm_packus_epi32(cis, cis); \
        __m128i p8 = _mm_packus_epi16(p16, p16); \
        uint32_t s4 = (uint32_t)_mm_cvtsi128_si32(p8); \
        memcpy(fu_s + c + k, &s4, 4); \
        uint64_t gs = g0_sh; \
        RF_CX_UPD_SH(cx_s, s4 & 0xFFu, gs); gs += g_step; \
        RF_CX_UPD_SH(cx_s, (s4 >> 8) & 0xFFu, gs); gs += g_step; \
        RF_CX_UPD_SH(cx_s, (s4 >> 16) & 0xFFu, gs); gs += g_step; \
        RF_CX_UPD_SH(cx_s, s4 >> 24, gs); \
        RF_CX_UPD4_AVX2_SH(cx_l1, cil1, g0_sh); \
        if (RF_LIKELY(have_seg) && _mm_movemask_epi8(_mm_cmpeq_epi32(ci0, _mm_set1_epi32((int)seg_fe0_32))) == 0xFFFF) { \
            seg_len += 4ULL; \
        } else { \
            uint32_t u0[4]; \
            _mm_storeu_si128((__m128i *)u0, ci0); \
            for (int j = 0; j < 4; j++) { \
                uint64_t code0 = (uint64_t)u0[j]; \
                if (RF_UNLIKELY(!have_seg)) { \
                    have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_fe0_32 = u0[j]; \
                    seg_len = 1ULL; seg_off_out[0] = (uint32_t)(c + (uint64_t)k + (uint64_t)j); n_seg0 = 1ULL; \
                } else if (RF_UNLIKELY(code0 < seg_fe0)) { \
                    return 1; \
                } else if (code0 > seg_fe0) { \
                    if (seg_len == 1ULL) has_sing0 = 1; \
                    seg_fe0 = code0; seg_fe0_32 = u0[j]; seg_len = 1ULL; \
                    seg_off_out[n_seg0++] = (uint32_t)(c + (uint64_t)k + (uint64_t)j); \
                } else { \
                    seg_len++; \
                } \
                last_fe0 = code0; \
            } \
        } \
    } \
    for (; k < nb; k++) { \
        double v0 = bf0[k], vs = bfs[k], vl1 = bfl1[k]; \
        double d0 = v0 - fb0, ds = vs - fb_s, dl1 = vl1 - fb_l1; \
        if (v0 >= mv || vs >= mv || vl1 >= mv || isnan(v0) || isnan(vs) || isnan(vl1) \
            || !(d0 >= 0.0 && d0 < 2147483647.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl1 >= 0.0 && dl1 < (double)span_l1)) return 1; \
        uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cl1i = (uint32_t)dl1; \
        if ((double)c0i != d0 || (double)csi != ds || (double)cl1i != dl1) return 1; \
        uint32_t gi = row_base + (uint32_t)(c + (uint64_t)k); \
        fu_s[c + k] = (uint8_t)csi; fu_l1[c + k] = cl1i; \
        RF_CX_UPD(cx_s, csi, gi); RF_CX_UPD(cx_l1, cl1i, gi); \
        if (HAS_L2) { \
            double vl2 = bfl2[k], dl2 = vl2 - fb_l2; \
            if (vl2 >= mv || isnan(vl2) || !(dl2 >= 0.0 && dl2 < (double)span_l2)) return 1; \
            uint32_t cl2i = (uint32_t)dl2; \
            if ((double)cl2i != dl2) return 1; \
            fu_l2[c + k] = cl2i; RF_CX_UPD(cx_l2, cl2i, gi); \
        } \
        uint64_t code0 = (uint64_t)c0i; \
        if (RF_UNLIKELY(!have_seg)) { \
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_fe0_32 = c0i; \
            seg_len = 1ULL; seg_off_out[0] = (uint32_t)(c + (uint64_t)k); n_seg0 = 1ULL; \
        } else if (RF_UNLIKELY(code0 < seg_fe0)) { \
            return 1; \
        } else if (code0 > seg_fe0) { \
            if (seg_len == 1ULL) has_sing0 = 1; \
            seg_fe0 = code0; seg_fe0_32 = c0i; seg_len = 1ULL; \
            seg_off_out[n_seg0++] = (uint32_t)(c + (uint64_t)k); \
        } else { \
            seg_len++; \
        } \
        last_fe0 = code0; \
    } \
    int tot_dbl = nb * r, i = 0, bad = 0; \
    __m256d macc1 = vzero, macc2 = vzero, macc3 = vzero; \
    for (; i + 16 <= tot_dbl; i += 16) { \
        macc  = _mm256_or_pd(macc,  _mm256_cmp_pd(_mm256_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ)); \
        macc1 = _mm256_or_pd(macc1, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i + 4), vmv, _CMP_NLT_UQ)); \
        macc2 = _mm256_or_pd(macc2, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i + 8), vmv, _CMP_NLT_UQ)); \
        macc3 = _mm256_or_pd(macc3, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i + 12), vmv, _CMP_NLT_UQ)); \
    } \
    macc = _mm256_or_pd(_mm256_or_pd(macc, macc1), _mm256_or_pd(macc2, macc3)); \
    for (; i + 4 <= tot_dbl; i += 4) { \
        macc = _mm256_or_pd(macc, _mm256_cmp_pd(_mm256_loadu_pd(bmod + i), vmv, _CMP_NLT_UQ)); \
    } \
    for (; i < tot_dbl; i++) bad |= (bmod[i] >= mv || isnan(bmod[i])); \
    if (RF_UNLIKELY(bad || (_mm256_movemask_pd(macc) != 0))) return 1; \
    st->have_seg = have_seg; st->has_sing0 = has_sing0; st->seg_fe0_32 = seg_fe0_32; \
    st->seg_fe0 = seg_fe0; st->seg_len = seg_len; st->n_seg0 = n_seg0; \
    st->c = c + (uint64_t)nb; st->first_fe0 = first_fe0; st->last_fe0 = last_fe0; \
    return 0; \
} while (0)

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_read_panel_block_3fe_avx2(
    int nb, int r, double mv, uint32_t row_base,
    const double * restrict bf0, double fb0, uint32_t * restrict seg_off_out,
    const double * restrict bfs, double fb_s, uint32_t span_s, uint8_t * restrict fu_s,
    const double * restrict bfl1, double fb_l1, uint32_t span_l1, uint32_t * restrict fu_l1,
    const double * restrict bmod, uint64_t * restrict cx_s, uint64_t * restrict cx_l1,
    rf_panel_raw_state_t * restrict st
) {
    const double *bfl2 = NULL; double fb_l2 = 0.0; uint32_t span_l2 = 0u;
    uint32_t *fu_l2 = NULL; uint64_t *cx_l2 = NULL;
    (void)bfl2; (void)fb_l2; (void)span_l2; (void)fu_l2; (void)cx_l2;
    RF_PANEL_BLOCK_AVX2_BODY(0);
}

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_read_panel_block_4fe_avx2(
    int nb, int r, double mv, uint32_t row_base,
    const double * restrict bf0, double fb0, uint32_t * restrict seg_off_out,
    const double * restrict bfs, double fb_s, uint32_t span_s, uint8_t * restrict fu_s,
    const double * restrict bfl1, double fb_l1, uint32_t span_l1, uint32_t * restrict fu_l1,
    const double * restrict bfl2, double fb_l2, uint32_t span_l2, uint32_t * restrict fu_l2,
    const double * restrict bmod, uint64_t * restrict cx_s, uint64_t * restrict cx_l1, uint64_t * restrict cx_l2,
    rf_panel_raw_state_t * restrict st
) {
    RF_PANEL_BLOCK_AVX2_BODY(1);
}
#undef RF_PANEL_BLOCK_AVX2_BODY

static RF_NOINLINE __attribute__((target("avx2,fma"))) int rf_read_panel_raw_avx2(
    int o1, int o2,
    int fv0, double fb0, uint32_t *seg_off_out,
    int fv_s, double fb_s, uint32_t span_s, uint8_t *fu_s,
    int fv_l1, double fb_l1, uint32_t span_l1, uint32_t *fu_l1,
    int fv_l2, double fb_l2, uint32_t span_l2, uint32_t *fu_l2,
    const int *bv_in, int r, double *model_out,
    uint32_t row_base, uint64_t *cx_s, uint64_t *cx_l1, uint64_t *cx_l2,
    uint64_t *n_seg0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *has_sing0_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int bv[4] = {0, 0, 0, 0};
    for (int j = 0; j < r; j++) bv[j] = bv_in[j];

    RF_ALIGN32 double bf0[64], bfs[64], bfl1[64], bfl2[64];
    rf_panel_raw_state_t st;
    memset(&st, 0, sizeof(st));
    const int has_l2 = (fv_l2 > 0);

    for (int o_base = o1; o_base <= o2; ) {
        int rem = o2 - o_base + 1;
        int nb = (rem > 64) ? 64 : rem;
        double *bmod = model_out + (size_t)st.c * (size_t)r;
        ST_retcode err_rc = 0;
        if (!has_l2 && r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else if (has_l2 && r == 2) {
            const int b0 = bv[0], b1 = bv[1];
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += 2) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                err_rc |= vdata(fv_l2, o, &bfl2[k]);
                err_rc |= vdata(b0, o, &rp[0]);
                err_rc |= vdata(b1, o, &rp[1]);
            }
        } else if (!has_l2) {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        } else {
            double *rp = bmod;
            for (int k = 0; k < nb; k++, rp += r) {
                int o = o_base + k;
                err_rc |= vdata(fv0, o, &bf0[k]);
                err_rc |= vdata(fv_s, o, &bfs[k]);
                err_rc |= vdata(fv_l1, o, &bfl1[k]);
                err_rc |= vdata(fv_l2, o, &bfl2[k]);
                for (int j = 0; j < r; j++) err_rc |= vdata(bv[j], o, &rp[j]);
            }
        }
        if (RF_UNLIKELY(err_rc != 0)) {
            for (int k = 0; k < nb; k++) {
                int o = o_base + k;
                ST_double tmp;
                ST_retcode rc = vdata(fv0, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_s, o, &tmp); if (rc) return -(int)rc;
                rc = vdata(fv_l1, o, &tmp); if (rc) return -(int)rc;
                if (has_l2) { rc = vdata(fv_l2, o, &tmp); if (rc) return -(int)rc; }
                for (int j = 0; j < r; j++) { rc = vdata(bv[j], o, &tmp); if (rc) return -(int)rc; }
            }
            return -198;
        }
        int bad = has_l2
            ? rf_read_panel_block_4fe_avx2(nb, r, mv, row_base, bf0, fb0, seg_off_out,
                bfs, fb_s, span_s, fu_s, bfl1, fb_l1, span_l1, fu_l1,
                bfl2, fb_l2, span_l2, fu_l2, bmod, cx_s, cx_l1, cx_l2, &st)
            : rf_read_panel_block_3fe_avx2(nb, r, mv, row_base, bf0, fb0, seg_off_out,
                bfs, fb_s, span_s, fu_s, bfl1, fb_l1, span_l1, fu_l1,
                bmod, cx_s, cx_l1, &st);
        if (RF_UNLIKELY(bad != 0)) { *fault_out = 1; return 0; }
        o_base += nb;
    }
    if (st.have_seg && st.seg_len == 1ULL) st.has_sing0 = 1;
    *n_seg0_out = st.n_seg0;
    *first_fe0_out = st.first_fe0;
    *last_fe0_out = st.last_fe0;
    *has_sing0_out = st.has_sing0;
    return 0;
}
#endif

static RF_NOINLINE int rf_read_panel_raw_scalar(
    int o1, int o2,
    int fv0, double fb0, uint32_t *seg_off_out,
    int fv_s, double fb_s, uint32_t span_s, uint8_t *fu_s,
    int fv_l1, double fb_l1, uint32_t span_l1, uint32_t *fu_l1,
    int fv_l2, double fb_l2, uint32_t span_l2, uint32_t *fu_l2,
    const int *bv_in, int r, double *model_out,
    uint32_t row_base, uint64_t *cx_s, uint64_t *cx_l1, uint64_t *cx_l2,
    uint64_t *n_seg0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *has_sing0_out, uint64_t *fault_out
) {
    ST_IIIDp vdata = RF_VDATA_FN;
    ST_double mv = SV_missval;
    int have_seg = 0, has_sing0 = 0;
    uint64_t seg_fe0 = 0, seg_len = 0, n_seg0 = 0, c = 0, first_fe0 = 0, last_fe0 = 0;
    const int has_l2 = (fv_l2 > 0);
    for (int o = o1; o <= o2; o++) {
        ST_double v0, vs, vl1, vl2 = 0.0;
        ST_retcode rc = vdata(fv0, o, &v0); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        rc = vdata(fv_s, o, &vs); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        rc = vdata(fv_l1, o, &vl1); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
        if (has_l2) { rc = vdata(fv_l2, o, &vl2); if (RF_UNLIKELY(rc != 0)) return -(int)rc; }
        double *rp = model_out + (size_t)c * (size_t)r;
        for (int j = 0; j < r; j++) {
            rc = vdata(bv_in[j], o, &rp[j]); if (RF_UNLIKELY(rc != 0)) return -(int)rc;
            if (RF_UNLIKELY(rp[j] >= mv || isnan(rp[j]))) { *fault_out = 1; return 0; }
        }
        double d0 = v0 - fb0, ds = vs - fb_s, dl1 = vl1 - fb_l1;
        if (RF_UNLIKELY(v0 >= mv || vs >= mv || vl1 >= mv || isnan(v0) || isnan(vs) || isnan(vl1)
            || !(d0 >= 0.0 && d0 < 2147483647.0) || !(ds >= 0.0 && ds < (double)span_s) || !(dl1 >= 0.0 && dl1 < (double)span_l1))) {
            *fault_out = 1; return 0;
        }
        uint32_t c0i = (uint32_t)d0, csi = (uint32_t)ds, cl1i = (uint32_t)dl1;
        if (RF_UNLIKELY((double)c0i != d0 || (double)csi != ds || (double)cl1i != dl1)) { *fault_out = 1; return 0; }
        uint32_t gi = row_base + (uint32_t)c;
        fu_s[c] = (uint8_t)csi; fu_l1[c] = cl1i;
        RF_CX_UPD(cx_s, csi, gi);
        RF_CX_UPD(cx_l1, cl1i, gi);
        if (has_l2) {
            double dl2 = vl2 - fb_l2;
            if (RF_UNLIKELY(vl2 >= mv || isnan(vl2) || !(dl2 >= 0.0 && dl2 < (double)span_l2))) { *fault_out = 1; return 0; }
            uint32_t cl2i = (uint32_t)dl2;
            if (RF_UNLIKELY((double)cl2i != dl2)) { *fault_out = 1; return 0; }
            fu_l2[c] = cl2i;
            RF_CX_UPD(cx_l2, cl2i, gi);
        }
        uint64_t code0 = (uint64_t)c0i;
        if (RF_UNLIKELY(!have_seg)) {
            have_seg = 1; first_fe0 = code0; seg_fe0 = code0; seg_len = 1ULL; seg_off_out[0] = (uint32_t)c; n_seg0 = 1ULL;
        } else if (RF_UNLIKELY(code0 < seg_fe0)) {
            *fault_out = 1; return 0;
        } else if (code0 > seg_fe0) {
            if (seg_len == 1ULL) has_sing0 = 1;
            seg_fe0 = code0; seg_len = 1ULL; seg_off_out[n_seg0++] = (uint32_t)c;
        } else {
            seg_len++;
        }
        last_fe0 = code0;
        c++;
    }
    if (have_seg && seg_len == 1ULL) has_sing0 = 1;
    *n_seg0_out = n_seg0;
    *first_fe0_out = first_fe0;
    *last_fe0_out = last_fe0;
    *has_sing0_out = has_sing0;
    return 0;
}

RF_HIDDEN int rf_read_panel_raw(
    int o1, int o2,
    int fv0, double fb0, uint32_t *seg_off_out,
    int fv_s, double fb_s, uint32_t span_s, uint8_t *fu_s,
    int fv_l1, double fb_l1, uint32_t span_l1, uint32_t *fu_l1,
    int fv_l2, double fb_l2, uint32_t span_l2, uint32_t *fu_l2,
    const int *bv_in, int r, double *model_out,
    uint32_t row_base, uint64_t *cx_s, uint64_t *cx_l1, uint64_t *cx_l2,
    uint64_t *n_seg0_out, uint64_t *first_fe0_out, uint64_t *last_fe0_out,
    int *has_sing0_out, uint64_t *fault_out
) {
    if (r <= 0 || r > 4 || span_s == 0u || span_s > 64u || span_l1 == 0u || span_l1 > 131072u) return -198;
    if (fv_l2 > 0 && (span_l2 == 0u || span_l2 > 131072u)) return -198;
    if (!cx_s || !cx_l1 || (fv_l2 > 0 && !cx_l2)) return -198;
    *n_seg0_out = 0; *first_fe0_out = 0; *last_fe0_out = 0; *has_sing0_out = 0; *fault_out = 0;
    if (o2 < o1) return 0;
#if RF_HAVE_X86_AVX2
    if (rf_has_avx512()) {
        return rf_read_panel_raw_avx512(
            o1, o2, fv0, fb0, seg_off_out, fv_s, fb_s, span_s, fu_s, fv_l1, fb_l1, span_l1, fu_l1,
            fv_l2, fb_l2, span_l2, fu_l2, bv_in, r, model_out, row_base, cx_s, cx_l1, cx_l2,
            n_seg0_out, first_fe0_out, last_fe0_out, has_sing0_out, fault_out
        );
    }
    if (rf_has_avx2()) {
        return rf_read_panel_raw_avx2(
            o1, o2, fv0, fb0, seg_off_out, fv_s, fb_s, span_s, fu_s, fv_l1, fb_l1, span_l1, fu_l1,
            fv_l2, fb_l2, span_l2, fu_l2, bv_in, r, model_out, row_base, cx_s, cx_l1, cx_l2,
            n_seg0_out, first_fe0_out, last_fe0_out, has_sing0_out, fault_out
        );
    }
#endif
    return rf_read_panel_raw_scalar(
        o1, o2, fv0, fb0, seg_off_out, fv_s, fb_s, span_s, fu_s, fv_l1, fb_l1, span_l1, fu_l1,
        fv_l2, fb_l2, span_l2, fu_l2, bv_in, r, model_out, row_base, cx_s, cx_l1, cx_l2,
        n_seg0_out, first_fe0_out, last_fe0_out, has_sing0_out, fault_out
    );
}

/* NaN is stored as Stata missing. Uses the checked `safestore` even under SD_FASTMODE: the
   unchecked `store` indexes variables by dataset position, not by varlist position (verified
   in Stata 19.5: store(2, ...) wrote into the dataset's second variable). */
RF_HIDDEN int rf_store_num(int var, const int *obs, int n, const double *v, int stride) {
    ST_double mv = SV_missval;
    for (int k = 0; k < n; k++) {
        double z = v[(size_t)k * (size_t)stride];
        ST_retcode rc = _stata_->safestore(var, obs[k], isnan(z) ? mv : z);
        if (rc) return rc;
    }
    return 0;
}

RF_HIDDEN int rf_is_str(int var) { return SF_var_is_string(var) ? 1 : 0; }
RF_HIDDEN int rf_is_strl(int var) { return SF_var_is_strl(var) ? 1 : 0; }

/* str# value into buf (at least 2046 bytes). Returns the length, or -rc on error. */
RF_HIDDEN int rf_read_str(int var, int obs, char *buf) {
    buf[0] = 0;
    ST_retcode rc = SF_sdata(var, obs, buf);
    if (rc) return -rc;
    return (int)strlen(buf);
}

/* strL: byte length of the value (excluding any terminator), or -rc. */
RF_HIDDEN int rf_strl_len(int var, int obs) {
    if (SF_var_is_binary(var, obs)) return -198;
    return SF_sdatalen(var, obs);
}

/* strL value into buf of capacity cap (len + 1). Returns the rc of SF_strldata (bytes copied or <0). */
RF_HIDDEN int rf_read_strl(int var, int obs, char *buf, int cap) { return SF_strldata(var, obs, buf, cap); }

RF_HIDDEN int rf_scal_save(const char *name, double v) {
    return SF_scal_save((char *)name, isnan(v) ? SV_missval : v);
}

RF_HIDDEN int rf_mat_rows(const char *name) { return SF_row((char *)name); }
RF_HIDDEN int rf_mat_cols(const char *name) { return SF_col((char *)name); }

/* Stores a row-major rows x cols block into an existing matrix of the same dimensions. */
RF_HIDDEN int rf_mat_store_all(const char *name, int rows, int cols, const double *v) {
    ST_double mv = SV_missval;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double z = v[(size_t)i * (size_t)cols + (size_t)j];
            ST_retcode rc = _stata_->safematstore((char *)name, i + 1, j + 1, isnan(z) ? mv : z);
            if (rc) return rc;
        }
    }
    return 0;
}

/* name "_x" sets local x of the calling program. */
RF_HIDDEN int rf_macro_save(const char *name, const char *value) {
    return SF_macro_save((char *)name, (char *)value);
}

RF_HIDDEN void rf_display(const char *s) {
    SF_display((char *)s);
    _stata_->spoutflush();
}

RF_HIDDEN void rf_error(const char *s) { SF_error((char *)s); }

/* Lets Stata process pending events, then reports whether Break was pressed. */
RF_HIDDEN int rf_poll_break(void) {
    SF_poll();
    return SW_stopflag ? 1 : 0;
}

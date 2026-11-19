/*
 * BLAS / LAPACK wrappers for the R package.
 *
 * R's headers (R_ext/BLAS.h, R_ext/Lapack.h) declare every Fortran routine
 * that takes character arguments with hidden string-length arguments
 * (FCLEN / FCONE), which the prototypes in SCS do not include. Under R_LANG,
 * scs_blas.h maps BLAS(x) / BLASC(x) to the scs_blas_* functions defined here.
 * Each wrapper has the same signature as the corresponding SCS prototype
 * and forwards to R's declaration. Only double precision is wrapped
 * (scs_blas.h keeps the old names for SFLOAT).
 */

#include "glbopts.h"
#include "scs_blas.h"

#if defined(R_LANG) && defined(USE_LAPACK) && !defined(SFLOAT)

#ifndef USE_FC_LEN_T
#define USE_FC_LEN_T
#endif
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <complex.h>

/* The wrappers pass blas_int pointers straight through to R's routines. */
typedef char
    scs_blas_int_check[(sizeof(blas_int) == sizeof(BLAS_INT)) ? 1 : -1];

#ifdef USE_CSD_CONE
/* Not declared in R_ext/Lapack.h */
extern void F77_NAME(zheevr)(const char *jobz, const char *range,
                             const char *uplo, const blas_int *n, Rcomplex *a,
                             const blas_int *lda, const double *vl,
                             const double *vu, const blas_int *il,
                             const blas_int *iu, const double *abstol,
                             blas_int *m, double *w, Rcomplex *z,
                             const blas_int *ldz, blas_int *isuppz,
                             Rcomplex *work, const blas_int *lwork,
                             double *rwork, const blas_int *lrwork,
                             blas_int *iwork, const blas_int *liwork,
                             blas_int *info FCLEN FCLEN FCLEN);
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Level 1 */
scs_float BLAS(nrm2)(blas_int *n, const scs_float *x, blas_int *incx) {
  return F77_CALL(dnrm2)(n, x, incx);
}

scs_float BLAS(dot)(const blas_int *n, const scs_float *x, const blas_int *incx,
                    const scs_float *y, const blas_int *incy) {
  return F77_CALL(ddot)(n, x, incx, y, incy);
}

void BLAS(axpy)(blas_int *n, const scs_float *a, const scs_float *x,
                blas_int *incx, scs_float *y, blas_int *incy) {
  F77_CALL(daxpy)(n, a, x, incx, y, incy);
}

void BLAS(scal)(const blas_int *n, const scs_float *sa, scs_float *sx,
                const blas_int *incx) {
  F77_CALL(dscal)(n, sa, sx, incx);
}

blas_int BLASI(amax)(blas_int *n, const scs_float *x, blas_int *incx) {
  return F77_CALL(idamax)(n, x, incx);
}

void BLASC(scal)(const blas_int *n, const double _Complex *sa,
                 double _Complex *sx, const blas_int *incx) {
  F77_CALL(zscal)(n, (const Rcomplex *)sa, (Rcomplex *)sx, incx);
}

/* Level 2 / 3 */
void BLAS(gemv)(const char *trans, const blas_int *m, const blas_int *n,
                const scs_float *alpha, const scs_float *a, const blas_int *lda,
                const scs_float *x, const blas_int *incx, const scs_float *beta,
                scs_float *y, const blas_int *incy) {
  F77_CALL(dgemv)(trans, m, n, alpha, a, lda, x, incx, beta, y, incy FCONE);
}

void BLAS(gemm)(const char *transa, const char *transb, blas_int *m,
                blas_int *n, blas_int *k, scs_float *alpha, scs_float *a,
                blas_int *lda, scs_float *b, blas_int *ldb, scs_float *beta,
                scs_float *c, blas_int *ldc) {
  F77_CALL(dgemm)(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c,
                  ldc FCONE FCONE);
}

void BLAS(syrk)(const char *uplo, const char *trans, const blas_int *n,
                const blas_int *k, const scs_float *alpha, const scs_float *a,
                const blas_int *lda, const scs_float *beta, scs_float *c,
                const blas_int *ldc) {
  F77_CALL(dsyrk)(uplo, trans, n, k, alpha, a, lda, beta, c, ldc FCONE FCONE);
}

void BLASC(herk)(const char *uplo, const char *trans, const blas_int *n,
                 const blas_int *k, const scs_float *alpha,
                 const double _Complex *a, const blas_int *lda,
                 const scs_float *beta, double _Complex *c,
                 const blas_int *ldc) {
  F77_CALL(zherk)(uplo, trans, n, k, alpha, (const Rcomplex *)a, lda, beta,
                  (Rcomplex *)c, ldc FCONE FCONE);
}

void BLAS(trsv)(const char *uplo, const char *trans, const char *diag,
                const blas_int *n, const scs_float *a, const blas_int *lda,
                scs_float *x, const blas_int *incx) {
  F77_CALL(dtrsv)(uplo, trans, diag, n, a, lda, x, incx FCONE FCONE FCONE);
}

void BLAS(trmv)(const char *uplo, const char *trans, const char *diag,
                const blas_int *n, const scs_float *a, const blas_int *lda,
                scs_float *x, const blas_int *incx) {
  F77_CALL(dtrmv)(uplo, trans, diag, n, a, lda, x, incx FCONE FCONE FCONE);
}

/* LAPACK */
void BLAS(gesv)(blas_int *n, blas_int *nrhs, scs_float *a, blas_int *lda,
                blas_int *ipiv, scs_float *b, blas_int *ldb, blas_int *info) {
  F77_CALL(dgesv)(n, nrhs, a, lda, ipiv, b, ldb, info);
}

void BLAS(getrs)(const char *trans, const blas_int *n, const blas_int *nrhs,
                 const scs_float *a, const blas_int *lda, const blas_int *ipiv,
                 scs_float *b, const blas_int *ldb, blas_int *info) {
  F77_CALL(dgetrs)(trans, n, nrhs, a, lda, ipiv, b, ldb, info FCONE);
}

void BLAS(geqp3)(const blas_int *m, const blas_int *n, scs_float *a,
                 const blas_int *lda, blas_int *jpvt, scs_float *tau,
                 scs_float *work, const blas_int *lwork, blas_int *info) {
  F77_CALL(dgeqp3)(m, n, a, lda, jpvt, tau, work, lwork, info);
}

void BLAS(ormqr)(const char *side, const char *trans, const blas_int *m,
                 const blas_int *n, const blas_int *k, const scs_float *a,
                 const blas_int *lda, const scs_float *tau, scs_float *c,
                 const blas_int *ldc, scs_float *work, const blas_int *lwork,
                 blas_int *info) {
  F77_CALL(dormqr)(side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork,
                   info FCONE FCONE);
}

void BLAS(potrf)(const char *uplo, blas_int *n, scs_float *a, blas_int *lda,
                 blas_int *info) {
  F77_CALL(dpotrf)(uplo, n, a, lda, info FCONE);
}

void BLAS(potrs)(const char *uplo, blas_int *n, blas_int *nrhs,
                 const scs_float *a, blas_int *lda, scs_float *b,
                 blas_int *ldb, blas_int *info) {
  F77_CALL(dpotrs)(uplo, n, nrhs, a, lda, b, ldb, info FCONE);
}

void BLAS(syev)(const char *jobz, const char *uplo, blas_int *n, scs_float *a,
                blas_int *lda, scs_float *w, scs_float *work, blas_int *lwork,
                blas_int *info) {
  F77_CALL(dsyev)(jobz, uplo, n, a, lda, w, work, lwork, info FCONE FCONE);
}

void BLAS(syevr)(const char *jobz, const char *range, const char *uplo,
                 blas_int *n, scs_float *a, blas_int *lda, scs_float *vl,
                 scs_float *vu, blas_int *il, blas_int *iu, scs_float *abstol,
                 blas_int *m, scs_float *w, scs_float *z, blas_int *ldz,
                 blas_int *isuppz, scs_float *work, blas_int *lwork,
                 blas_int *iwork, blas_int *liwork, blas_int *info) {
  F77_CALL(dsyevr)(jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w,
                   z, ldz, isuppz, work, lwork, iwork, liwork,
                   info FCONE FCONE FCONE);
}

void BLAS(gesvd)(const char *jobu, const char *jobvt, const blas_int *m,
                 const blas_int *n, scs_float *a, const blas_int *lda,
                 scs_float *s, scs_float *u, const blas_int *ldu, scs_float *vt,
                 const blas_int *ldvt, scs_float *work, const blas_int *lwork,
                 blas_int *info) {
  F77_CALL(dgesvd)(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork,
                   info FCONE FCONE);
}

#ifdef USE_CSD_CONE
void BLASC(heevr)(const char *jobz, const char *range, const char *uplo,
                  blas_int *n, double _Complex *a, blas_int *lda, scs_float *vl,
                  scs_float *vu, blas_int *il, blas_int *iu, scs_float *abstol,
                  blas_int *m, scs_float *w, double _Complex *z, blas_int *ldz,
                  blas_int *isuppz, double _Complex *cwork, blas_int *lcwork,
                  scs_float *rwork, blas_int *lrwork, blas_int *iwork,
                  blas_int *liwork, blas_int *info) {
  F77_CALL(zheevr)(jobz, range, uplo, n, (Rcomplex *)a, lda, vl, vu, il, iu,
                   abstol, m, w, (Rcomplex *)z, ldz, isuppz,
                   (Rcomplex *)cwork, lcwork, rwork, lrwork, iwork, liwork,
                   info FCONE FCONE FCONE);
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* R_LANG && USE_LAPACK && !SFLOAT */

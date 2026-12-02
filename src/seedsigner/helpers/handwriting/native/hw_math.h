/*
 * Mathematical functions of the handwriting library, without the C math
 * library: the same bits on every machine, those
 * of the functions that numpy and Python call on the Raspberry Pi (glibc
 * 2.28, no FMA), except exp. To be compiled with -ffp-contract=off.
 *
 * hw_exp, hw_log: correctly rounded (CORE-MATH). The log of glibc 2.28 is
 *   correctly rounded; its exp (IBM, without its slow path) differs by one
 *   ulp on about 0.08 % of the inputs, and no free implementation gives it.
 * hw_log1p, hw_log1pf: fdlibm as in glibc 2.28.
 * hw_expf, hw_logf: ARM optimized routines as in glibc 2.28 and later.
 * hw_fma, hw_scalbn: musl (exact operations).
 */
#ifndef HW_MATH_H
#define HW_MATH_H

double hw_fma(double x, double y, double z);
double hw_scalbn(double x, int n);
double hw_exp(double x);
double hw_log(double x);
double hw_log1p(double x);
float hw_log1pf(float x);
float hw_expf(float x);
float hw_logf(float x);

#endif

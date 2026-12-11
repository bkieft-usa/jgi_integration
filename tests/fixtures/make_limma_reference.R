# Reference values from R/limma for tests/test_stats_engine.py.
# Run from the repository root:  Rscript tests/fixtures/make_limma_reference.R
# Needs R with limma (Bioconductor). eBayes uses legacy = TRUE: the classic moment estimator of the
# prior (Smyth 2004) that tools/explorer_bundle/stats.py implements; limma >= 3.61 otherwise
# switches to a different estimator when features have unequal residual df. The CSVs it writes are committed, so the Python tests
# do not need R.
suppressPackageStartupMessages(library(limma))
out <- "tests/fixtures/limma_reference"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
w <- function(x, name) write.csv(x, file.path(out, paste0(name, ".csv")), row.names = TRUE)
set.seed(20261207)

# Repeated-measures design: 8 subjects (4 per treatment), each sampled at 3 times
subject <- factor(rep(sprintf("s%d", 1:8), each = 3))
trt <- factor(rep(c("A", "B"), each = 12))
time <- factor(rep(c("t1", "t2", "t3"), times = 8))
targets <- data.frame(sample = sprintf("x%02d", 1:24), subject, trt, time)
G <- 400
amean <- runif(G, 2, 14)
sdv <- 0.25 + 1.5 / sqrt(amean)                     # mean-variance trend
subj_eff <- matrix(rnorm(G * 8, sd = 0.6 * sdv), G, 8)
y <- matrix(rnorm(G * 24, mean = amean, sd = sdv), G, 24) + subj_eff[, as.integer(subject)]
de <- 1:40
y[de, trt == "B"] <- y[de, trt == "B"] + 1.2
y[41:70, time == "t3"] <- y[41:70, time == "t3"] - 0.9
y[sample(G * 24, 30)] <- NA                         # scattered missing values
rownames(y) <- sprintf("f%03d", 1:G); colnames(y) <- targets$sample
w(y, "y"); w(targets, "targets")

design <- model.matrix(~ trt + time)
w(design, "design_additive")

# 1. OLS + eBayes(trend)
fit <- lmFit(y, design)
cm <- cbind(trtB = c(0, 1, 0, 0), t3_vs_t2 = c(0, 0, -1, 1))
fit2 <- eBayes(contrasts.fit(fit, cm), trend = TRUE, legacy = TRUE)
w(data.frame(sigma = fit$sigma, df_residual = fit$df.residual, Amean = fit$Amean, s2_post = fit2$s2.post,
             df_total = fit2$df.total, s2_prior = fit2$s2.prior), "ols_trend_fit")
w(data.frame(df_prior = fit2$df.prior), "ols_trend_dfprior")
w(data.frame(t_trtB = fit2$t[, 1], p_trtB = fit2$p.value[, 1], logFC_trtB = fit2$coefficients[, 1],
             t_t3t2 = fit2$t[, 2], p_t3t2 = fit2$p.value[, 2]), "ols_trend_tests")
fitF <- eBayes(contrasts.fit(fit, cbind(c(0, 0, 1, 0), c(0, 0, 0, 1))), trend = TRUE, legacy = TRUE)
w(data.frame(F = fitF$F, p = fitF$F.p.value), "ols_trend_F_time")
fit_nt <- eBayes(contrasts.fit(fit, cm), trend = FALSE, legacy = TRUE)
w(data.frame(s2_post = fit_nt$s2.post, t_trtB = fit_nt$t[, 1], p_trtB = fit_nt$p.value[, 1]), "ols_notrend_tests")
w(data.frame(df_prior = fit_nt$df.prior, s2_prior = fit_nt$s2.prior), "ols_notrend_prior")

# 2. Repeated measures
yc <- y[complete.cases(y), ]
w(yc, "y_complete")
dc <- duplicateCorrelation(yc, design, block = subject)
w(data.frame(consensus = dc$consensus.correlation), "dupcor_consensus")
w(data.frame(atanh_rho = dc$atanh.correlations, row.names = rownames(yc)), "dupcor_atanh")
fitb <- lmFit(yc, design, block = subject, correlation = dc$consensus.correlation)
fitb2 <- eBayes(contrasts.fit(fitb, cm), trend = TRUE, legacy = TRUE)
w(data.frame(sigma = fitb$sigma, t_trtB = fitb2$t[, 1], p_trtB = fitb2$p.value[, 1],
             t_t3t2 = fitb2$t[, 2], p_t3t2 = fitb2$p.value[, 2], s2_post = fitb2$s2.post), "block_trend_tests")

# 3. voom
lib <- round(runif(24, 1e6, 4e6))
mu <- 2^(matrix(amean, G, 24) - 4) * matrix(lib / 1e6, G, 24, byrow = TRUE)
counts <- matrix(rnbinom(G * 24, mu = mu, size = 8), G, 24)
counts[de, trt == "B"] <- rnbinom(length(de) * 12, mu = mu[de, trt == "B"] * 2.5, size = 8)
rownames(counts) <- rownames(y); colnames(counts) <- targets$sample
w(counts, "counts"); w(data.frame(lib_size = lib, row.names = targets$sample), "lib_size")
v <- voom(counts, design, lib.size = lib)
w(v$E, "voom_E"); w(v$weights, "voom_weights")
fv <- eBayes(contrasts.fit(lmFit(v, design), cm), legacy = TRUE)
w(data.frame(t_trtB = fv$t[, 1], p_trtB = fv$p.value[, 1]), "voom_tests")
vb <- voom(counts, design, lib.size = lib, block = subject, correlation = 0.3)
w(vb$weights, "voom_block_weights")
dcv <- duplicateCorrelation(vb, design, block = subject)
w(data.frame(consensus = dcv$consensus.correlation), "voom_dupcor_consensus")

# 4. Set tests
sets <- list(up = 1:25, mixed = c(31:40, 41:50), flat = 201:240, time = 41:70, single = 300)
idx <- data.frame(set = rep(names(sets), lengths(sets)), row = unlist(sets))
write.csv(idx, file.path(out, "sets.csv"), row.names = FALSE)
fr <- fry(yc, index = lapply(sets, function(s) which(rownames(yc) %in% rownames(y)[s])),
          design = design, contrast = cm[, "trtB"], sort = "none")
w(fr, "fry_trtB")
frb <- fry(yc, index = lapply(sets, function(s) which(rownames(yc) %in% rownames(y)[s])), design = design,
           contrast = cm[, "t3_vs_t2"], block = subject, correlation = dc$consensus.correlation, sort = "none")
w(frb, "fry_block_t3t2")
frt <- fry(yc, index = lapply(sets, function(s) which(rownames(yc) %in% rownames(y)[s])), design = design,
           contrast = cm[, "trtB"], trend.var = TRUE, sort = "none")
w(frt, "fry_trend_trtB")
ca <- camera(yc, index = lapply(sets, function(s) which(rownames(yc) %in% rownames(y)[s])), design = design,
             contrast = cm[, "trtB"], sort = FALSE)   # default inter.gene.cor = 0.01
w(ca, "camera_trtB")
cat("written to", out, "\n")

# r_example.R - reading a faostat-corr-explorer store export from R
#
# Produce the parquet file first (review item B7):
#
#   faostat-corr export-store --out correlations.parquet
#   faostat-corr export-store --out correlations.parquet --config-hash <hash>
#
# --config-hash narrows the export to one build configuration; without it,
# the export can hold several configurations at once (architecture.md
# §6.4 - e.g. an aggregates-included and an aggregates-excluded build of
# the same domain), so filter on config_hash below before comparing r/n
# across rows, exactly as the app's own Leaderboard page does.
#
# Requires the `arrow` package: install.packages("arrow")

library(arrow)
library(dplyr)

correlations <- read_parquet("correlations.parquet")

# --- Pin to one build configuration -----------------------------------------
#
# Every row carries its own config_hash, transform, method, and thresholds
# (exclude_aggregates, min_variable_coverage, winsorize, year_from, year_to,
# area_scope, mechanical) - the same provenance columns the app's export
# "About" sheet documents (review item B6). Two rows with different
# config_hash values are not comparable: they may cover the same pair under
# different transforms or scopes. Inspect what is present, then filter to a
# single config_hash before doing anything else.

configs <- correlations %>%
  distinct(config_hash, transform, method, exclude_aggregates,
           min_variable_coverage, winsorize, mechanical,
           year_from, year_to, area_scope, built_at) %>%
  arrange(desc(built_at))

print(configs)

active_config_hash <- configs$config_hash[1]  # most recently built, by default
board <- correlations %>% filter(config_hash == active_config_hash)

# --- Top correlates of one variable -----------------------------------------
#
# Variables are identified by (domain, element_code:item_code) - var_a/var_b
# are stored as "element_code:item_code" strings, with domain_a/domain_b
# alongside (storage/correlation_store.py's own _variable_str). Adjust the
# domain/target_variable below to a real one from your own build (e.g. QCL's
# wheat production is domain "QCL", element 5510, item 15).

target_domain <- "QCL"
target_variable <- "5510:15"

top_correlates <- board %>%
  filter(
    (domain_a == target_domain & var_a == target_variable) |
    (domain_b == target_domain & var_b == target_variable)
  ) %>%
  # A pair can appear with the target on either side (var_a or var_b) - swap
  # onto a consistent "this / other" orientation so sorting and printing
  # don't need to special-case which side matched.
  mutate(
    other_domain = if_else(domain_a == target_domain & var_a == target_variable,
                            domain_b, domain_a),
    other_variable = if_else(domain_a == target_domain & var_a == target_variable,
                              var_b, var_a)
  ) %>%
  arrange(desc(abs(r))) %>%
  select(other_domain, other_variable, r, n, transform, method, relationship)

print(head(top_correlates, 20))

# relationship (review item A4): "identity"/"same_item"/"derived_domain" pairs
# are related by construction, not by any genuine co-movement - filter them
# out for a cleaner list, the same "hide pairs related by definition" toggle
# the app's own pages offer:
#
#   top_correlates %>% filter(relationship == "none")

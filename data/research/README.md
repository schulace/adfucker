# brands.csv methodology (Step 1a)

- Ranks 1–49: Ad Age Datacenter "Brand Report 2026" global top 50 (2025 estimated worldwide spend),
  read from Meio & Mensagem's reproduction (adage.com returns 403). Suntory Holdings (#41) dropped: private.
  US filers cross-checked against 10-K XBRL; "= match" where within ~5%.
- Ranks 50–100: next-largest *filed* figures. US/20-F filers from SEC XBRL frames
  (scripts/sec_ad_spend.sh, concept preference AdvertisingExpense > MarketingAndAdvertisingExpense > MarketingExpense),
  non-SEC companies from annual reports / S&P data (marked low where not matched to the primary filing).
- metric_definition leading token: adage_estimate | advertising | marketing | A&P. These are NOT like-for-like:
  Ad Age adds promotion/unmeasured spend; "marketing" can include staff costs and consumer incentives.
- FX: IRS 2025 yearly averages (EUR 0.886, GBP 0.759, JPY 149.632, CNY 7.129, KRW 1421.779 per USD).
- brands column: "Name (reason) | ..."; the first entry is always the corporate logo.

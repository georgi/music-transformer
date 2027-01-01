# Listening cost for the first 50 songs

I sent 123 minutes and 39 seconds of rendered audio into the same conversation across 32 audio results. I stopped at 50 songs. The session recorded 29 context compactions during playback. The last audio result was followed by an interruption, so the estimate below covers the completed calls in that window. Individual calls reused much of the same context.

| Completed calls on 15 December, UTC | Uncached input | Cached input | Output | Standard API equivalent |
|---|---:|---:|---:|---:|
| Listening window, 08:00:56–08:23:18 | 1,722,571 | 6,366,300 | 11,556 | $16.79 |
| Entire study turn, including that window | 1,776,125 | 8,875,985 | 23,959 | $18.72 |

The estimate uses the [standard GPT-6.3 Astra API rates](https://developers.openai.com/api/docs/pricing/) of $8 per million uncached input tokens, $0.40 cached and $40 output. The 43 completed calls in the listening window correspond to about 420 credits at the [standard personal-plan rate](https://help.openai.com/en/articles/12642688-chatgpt-rate-card-plus-and-pro-plans). Neither calculation establishes a charge or converts directly to included weekly usage.

In 28 calls following an audio result and compaction, uncached input averaged 60,648 tokens. Three earlier audio calls without that compaction averaged 3,192. Different song lengths and context sizes limit the comparison. Most of the expense came from rereading context across calls. The peak single input was 200,308 tokens. The 8.09 million cumulative input count includes repeated reads.

For this session, the account-wide seven-day meter read 0% used at 07:53, 1% at 08:04, 2% at 08:16 and 3% at 08:25. The reset timestamp stayed the same across those readings. That suggests about 2–3 percentage points for this period including other activity. The older 100% reading belonged to a different allowance window. Weekly usage is rounded and cannot be attributed exactly to one job.

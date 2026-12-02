#include "logging.h"
#include "results.h"
#include "test_settings.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <sstream>

// Feed deterministic callback times into the unmodified LoadGen accounting and scorer.
int main() {
  std::size_t count;
  std::int64_t origin, final_done;
  if (!(std::cin >> count >> origin >> final_done) || count < 2) return 2;
  mlperf::TestSettings settings;
  settings.scenario = mlperf::TestScenario::Server;
  settings.mode = mlperf::TestMode::PerformanceOnly;
  settings.use_token_latencies = true;
  mlperf::logging::AsyncLog log;
  std::ostringstream detail, accuracy;
  mlperf::PerfClock::time_point zero{};
  log.SetLogFiles(&std::cout, &detail, &accuracy, false, false, zero);
  log.SetUseTokens(true);
  log.SetNeedsFirstToken(true);
  log.RestartLatencyRecording(0, count);
  std::int64_t last_scheduled = 0;
  for (std::size_t i = 0; i < count; ++i) {
    std::int64_t scheduled, first, done, tokens;
    if (!(std::cin >> scheduled >> first >> done >> tokens) || tokens < 2) return 2;
    log.RecordTokenCompletion(i, zero + std::chrono::nanoseconds(first), first - scheduled);
    log.RecordSampleCompletion(i, zero + std::chrono::nanoseconds(done), done - scheduled, tokens);
    last_scheduled = scheduled;
  }
  mlperf::loadgen::PerformanceResult result{};
  result.sample_latencies = log.GetLatenciesBlocking(count);
  result.queries_issued = count;
  result.max_latency = log.GetMaxLatencySoFar() / 1e9;
  result.final_query_scheduled_time = (last_scheduled - origin) / 1e9;
  result.final_query_issued_time = result.final_query_scheduled_time;
  result.final_query_all_samples_done_time = (final_done - origin) / 1e9;
  result.token_results = {log.GetTokenLatencies(count), log.GetTimePerOutputToken(count),
                          log.GetTokensPerSample(count)};
  mlperf::loadgen::TestSettingsInternal normalized(settings, count, count);
  mlperf::loadgen::PerformanceSummary summary{"virtual callback replay", normalized, result};
  mlperf::AsyncSummary output(log);
  summary.LogSummary(output);
  return 0;
}

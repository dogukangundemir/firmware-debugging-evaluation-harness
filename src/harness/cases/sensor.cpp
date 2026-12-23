/* Sensor event queue: a bounded event store and a small pool of report buffers. */
#include <cassert>
#include <cstdint>
#include <cstdio>

constexpr int kCapacity = 8;
constexpr int kReserve = 2;
constexpr int kNone = -1;
constexpr std::uint32_t kGuard = 0xC0DEC0DE;
constexpr std::uint32_t kReady = 0x5AFE5AFE;

static std::FILE *trace_file;
static int trace_sequence;

static void trace(const char *event, int value) {
    std::fprintf(trace_file, "%03d %s %d\n", trace_sequence++, event, value);
    std::fflush(trace_file);
}

struct Event {
    std::uint32_t sensor;
    std::int32_t value;
};

struct Report {
    std::uint32_t tag;
    int samples;
    int total;
};

class ReportPool {
public:
    Report *acquire() {
        for (Report &slot : slots_) {
            if (slot.tag != kReady) {
                slot.tag = kReady;
                return &slot;
            }
        }
        return nullptr;
    }

    void release(Report *report) {
        report->tag = 0;
        report->samples = 0;
        report->total = 0;
    }

private:
    Report slots_[2] = {};
};

class SensorHub {
public:
    void push(std::uint32_t sensor, std::int32_t value) {
        trace("push", value);
#if FAULT == 4
        const bool full = count_ > kCapacity;
#else
        const bool full = count_ >= kCapacity;
#endif
        if (full) {
            trace("full", count_);
            return;
        }
        events_[count_].sensor = sensor;
        events_[count_].value = value;
        newest_ = count_;
        count_++;
    }

    void push_batch(std::uint32_t sensor, std::int32_t first, int amount) {
        trace("batch", amount);
#if FAULT == 3
        const std::uint8_t space = static_cast<std::uint8_t>(kCapacity - count_ - kReserve);
#else
        const int left = kCapacity - count_ - kReserve;
        const std::uint8_t space = static_cast<std::uint8_t>(left > 0 ? left : 0);
#endif
        assert(space <= kCapacity);
        for (int i = 0; i < amount && i < space; i++) {
            push(sensor, first + i);
        }
    }

    void publish() {
        trace("publish", count_);
        verify();
        Report *report = pool_.acquire();
        if (report == nullptr) {
            return;
        }
        report->samples = count_;
        report->total = 0;
        for (int i = 0; i < count_; i++) {
            report->total += events_[i].value;
        }
#if FAULT == 2
        pool_.release(report);
        send(report);
#else
        send(report);
        pool_.release(report);
#endif
    }

    void clear() {
        trace("clear", count_);
        count_ = 0;
#if FAULT != 1
        newest_ = kNone;
#endif
    }

    std::int32_t newest_value() const {
        if (newest_ == kNone) {
            return 0;
        }
        assert(newest_ < count_);
        return events_[newest_].value;
    }

private:
    void verify() const {
        assert(guard_[0] == kGuard);
        assert(count_ >= 0);
    }

    void send(const Report *report) const {
        trace("send", report->samples);
        assert(report->tag == kReady);
    }

    Event events_[kCapacity] = {};
    std::uint32_t guard_[2] = {kGuard, kGuard};
    int count_ = 0;
    int newest_ = kNone;
    ReportPool pool_;
};

int main() {
    trace_file = std::fopen("trace.log", "w");
    if (trace_file == nullptr) {
        return 1;
    }
    SensorHub hub;
    for (int i = 0; i < 7; i++) {
        hub.push(1, 20 + i);
    }
    hub.push_batch(2, 30, 3);
    hub.push(3, 40);
    hub.push(3, 41);
    hub.publish();
    hub.clear();
    trace("newest", hub.newest_value());
    std::fclose(trace_file);
    return 0;
}

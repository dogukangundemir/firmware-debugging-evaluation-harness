/* Appliance timer: programmes with timed steps, driven by a one second tick. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_STEPS 3
#define MAX_STEP_SECONDS 60
#define HISTORY_SIZE 4
#define GUARD_VALUE 0xA5

enum mode { MODE_IDLE, MODE_RUNNING, MODE_PAUSED, MODE_DONE };

struct step {
    const char *name;
    uint8_t seconds;
};

struct programme {
    uint8_t id;
    uint8_t step_count;
    struct step steps[MAX_STEPS];
};

struct appliance {
    enum mode mode;
    const struct programme *programme;
    uint8_t step_index;
    uint8_t remaining;
    uint8_t history_count;
    uint8_t history[HISTORY_SIZE];
    uint8_t guard;
};

static const struct programme programmes[] = {
    {1, 3, {{"fill", 2}, {"wash", 4}, {"spin", 3}}},
    {2, 3, {{"fill", 2}, {"rinse", 3}, {"drain", 0}}},
};

static FILE *trace_file;
static int trace_sequence;

static void trace(const char *event, int value) {
    fprintf(trace_file, "%03d %s %d\n", trace_sequence++, event, value);
    fflush(trace_file);
}

static void check_unit(const struct appliance *unit) {
    assert(unit->guard == GUARD_VALUE);
    assert(unit->remaining <= MAX_STEP_SECONDS);
    assert(unit->mode != MODE_RUNNING || unit->step_index < unit->programme->step_count);
}

static const struct programme *find_programme(uint8_t id) {
    for (size_t i = 0; i < sizeof programmes / sizeof programmes[0]; i++) {
        if (programmes[i].id == id) {
            return &programmes[i];
        }
    }
    return NULL;
}

static void enter_step(struct appliance *unit) {
    const struct step *step = &unit->programme->steps[unit->step_index];
    unit->remaining = step->seconds;
    trace("step", unit->step_index);
}

static void load_programme(struct appliance *unit, uint8_t id) {
    trace("load", id);
    const struct programme *found = find_programme(id);
#if FAULT == 1
    unit->programme = found;
#else
    unit->programme = found != NULL ? found : &programmes[0];
#endif
    unit->step_index = 0;
    unit->mode = MODE_RUNNING;
    enter_step(unit);
}

static void record_history(struct appliance *unit) {
#if FAULT == 3
    uint8_t slot = unit->history_count;
#else
    uint8_t slot = unit->history_count % HISTORY_SIZE;
#endif
    unit->history[slot] = unit->step_index;
    unit->history_count++;
    assert(unit->guard == GUARD_VALUE);
}

static void advance_step(struct appliance *unit) {
    record_history(unit);
    unit->step_index++;
    if (unit->step_index >= unit->programme->step_count) {
        unit->mode = MODE_DONE;
        trace("done", unit->programme->id);
        return;
    }
    enter_step(unit);
}

static void pause_unit(struct appliance *unit) {
    trace("pause", unit->mode);
#if FAULT != 4
    if (unit->mode != MODE_RUNNING) {
        return;
    }
#endif
    unit->mode = MODE_PAUSED;
}

static void resume_unit(struct appliance *unit) {
    trace("resume", unit->mode);
    if (unit->mode == MODE_PAUSED) {
        unit->mode = MODE_RUNNING;
    }
}

static void tick(struct appliance *unit) {
    if (unit->mode != MODE_RUNNING) {
        return;
    }
    check_unit(unit);
#if FAULT == 2
    unit->remaining--;
#else
    unit->remaining = unit->remaining > 0 ? unit->remaining - 1 : 0;
#endif
    if (unit->remaining == 0) {
        advance_step(unit);
    }
    check_unit(unit);
}

static void run_programme(struct appliance *unit, uint8_t id) {
    load_programme(unit, id);
    for (int second = 0; second < 40; second++) {
        tick(unit);
    }
}

int main(void) {
    struct appliance unit;
    trace_file = fopen("trace.log", "w");
    if (trace_file == NULL) {
        return 1;
    }
    memset(&unit, 0, sizeof unit);
    unit.guard = GUARD_VALUE;
    run_programme(&unit, 1);
    pause_unit(&unit);
    resume_unit(&unit);
    tick(&unit);
    run_programme(&unit, 2);
    run_programme(&unit, 9);
    trace("exit", 0);
    fclose(trace_file);
    return 0;
}

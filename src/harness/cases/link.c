/* Link state machine with invented messages, a frame pool and a bearer table. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define POOL_SIZE 2
#define MAX_BEARERS 3
#define FRAME_LIVE 0x4652414Du

enum link_state { LINK_DOWN, LINK_SYNC, LINK_ACTIVE };
enum message { MSG_BEACON, MSG_GRANT, MSG_DATA, MSG_ACK, MSG_NACK, MSG_DROP };

struct frame {
    uint32_t tag;
    uint8_t bearer;
    uint8_t length;
    struct frame *next;
};

struct bearer {
    uint8_t id;
    uint32_t bytes;
};

struct link {
    enum link_state state;
    int cell_id;
    struct frame pool[POOL_SIZE];
    struct frame *queue;
    struct bearer bearers[MAX_BEARERS];
    int bearer_count;
    int active_bearer;
};

static const char *const message_names[] = {"beacon", "grant", "data", "ack", "nack", "drop"};
static FILE *trace_file;
static int trace_sequence;

static void trace(const char *event, int value) {
    fprintf(trace_file, "%03d %s %d\n", trace_sequence++, event, value);
    fflush(trace_file);
}

static struct frame *acquire_frame(struct link *link) {
    for (int i = 0; i < POOL_SIZE; i++) {
        if (link->pool[i].tag != FRAME_LIVE) {
            return &link->pool[i];
        }
    }
    return NULL;
}

static void release_frame(struct frame *frame) {
    frame->tag = 0;
}

static struct bearer *current_bearer(struct link *link) {
    assert(link->active_bearer < link->bearer_count);
    return &link->bearers[link->active_bearer];
}

static void transmit(const struct link *link, const struct frame *frame) {
    assert(link->cell_id != 0);
    assert(frame->tag == FRAME_LIVE);
    trace("transmit", frame->length);
}

static void on_beacon(struct link *link, int cell_id) {
    if (link->state != LINK_DOWN) {
        return;
    }
    link->cell_id = cell_id;
    link->state = LINK_SYNC;
}

static void on_grant(struct link *link) {
#if FAULT != 1
    if (link->state != LINK_SYNC) {
        return;
    }
#endif
    link->state = LINK_ACTIVE;
}

static void on_data(struct link *link, int length) {
    if (link->state != LINK_ACTIVE) {
        return;
    }
    struct bearer *bearer = current_bearer(link);
    struct frame *frame = acquire_frame(link);
#if FAULT != 3
    if (frame == NULL) {
        trace("busy", length);
        return;
    }
#endif
    frame->tag = FRAME_LIVE;
    frame->bearer = bearer->id;
    frame->length = (uint8_t)length;
    frame->next = link->queue;
    link->queue = frame;
    bearer->bytes += (uint32_t)length;
    transmit(link, frame);
}

static void on_ack(struct link *link) {
    for (struct frame *frame = link->queue; frame != NULL; frame = frame->next) {
        release_frame(frame);
    }
#if FAULT != 2
    link->queue = NULL;
#endif
}

static void on_nack(struct link *link) {
    for (struct frame *frame = link->queue; frame != NULL; frame = frame->next) {
        transmit(link, frame);
    }
}

static void drop_bearer(struct link *link, int id) {
    int position = 0;
    while (position < link->bearer_count && link->bearers[position].id != id) {
        position++;
    }
    if (position == link->bearer_count) {
        return;
    }
    for (int i = position; i + 1 < link->bearer_count; i++) {
        link->bearers[i] = link->bearers[i + 1];
    }
    link->bearer_count--;
#if FAULT != 4
    if (link->active_bearer >= link->bearer_count) {
        link->active_bearer = 0;
    }
#endif
}

static void dispatch(struct link *link, enum message message, int value) {
    trace(message_names[message], value);
    switch (message) {
    case MSG_BEACON: on_beacon(link, value); break;
    case MSG_GRANT: on_grant(link); break;
    case MSG_DATA: on_data(link, value); break;
    case MSG_ACK: on_ack(link); break;
    case MSG_NACK: on_nack(link); break;
    case MSG_DROP: drop_bearer(link, value); break;
    }
}

int main(void) {
    static const struct { enum message message; int value; } script[] = {
        {MSG_GRANT, 0}, {MSG_DATA, 10}, {MSG_BEACON, 7}, {MSG_GRANT, 0}, {MSG_DATA, 12},
        {MSG_DATA, 14}, {MSG_DATA, 16}, {MSG_NACK, 0}, {MSG_ACK, 0}, {MSG_NACK, 0},
        {MSG_DROP, 2}, {MSG_DATA, 18}, {MSG_ACK, 0},
    };
    struct link link;
    trace_file = fopen("trace.log", "w");
    if (trace_file == NULL) {
        return 1;
    }
    memset(&link, 0, sizeof link);
    link.bearers[0].id = 1;
    link.bearers[1].id = 2;
    link.bearer_count = 2;
    link.active_bearer = 1;
    for (size_t i = 0; i < sizeof script / sizeof script[0]; i++) {
        dispatch(&link, script[i].message, script[i].value);
    }
    fclose(trace_file);
    return 0;
}

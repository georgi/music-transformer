// Streaming Standard MIDI File diagnostics. Compiled on demand by midi_raw.py.
// Keep program state local to each track/channel, matching the Symusic importer.
// This reader only measures events. The project's importer remains authoritative.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

using byte = uint8_t;
using count = int64_t;
struct Invalid {
    const char* message;
};

struct Reader {
    const byte* p;
    size_t left;

    const byte* take(size_t n) {
        if (n > left) throw Invalid{"truncated"};
        auto start = p;
        p += n;
        left -= n;
        return start;
    }
    byte get() { return *take(1); }
    byte data() {
        byte b = get();
        if (b > 127) throw Invalid{"bad_data"};
        return b;
    }
    uint32_t number(int bytes) {
        uint32_t v = 0;
        while (bytes--) v = (v << 8) | get();
        return v;
    }
    uint32_t vlq() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            byte b = get();
            v = (v << 7) | (b & 127);
            if (!(b & 128)) return v;
        }
        throw Invalid{"bad_vlq"};
    }
    Reader chunk(const char* type) {
        if (std::memcmp(take(4), type, 4)) throw Invalid{"bad_chunk"};
        auto n = number(4);
        return {take(n), n};
    }
};

#define MIDI_FIELDS(X) \
 X(format) X(tracks) X(tpq) X(last_tick) X(last_attack) X(note_ons) X(drum_ons) \
 X(effect_ons) X(pitched_oob) X(drum_oob) X(unpaired_ons) X(extra_offs) X(retriggers) \
 X(same_tick_duplicates) X(peak_raw_onset) X(sub_grid) X(long_notes) X(zero_length) \
 X(off_grid) X(program_events) X(drum_program_events) X(initial_programs) \
 X(repeated_programs) X(played_changes) X(family_changes) X(short_runs) \
 X(switched_held) X(peak_channel_changes) X(attack_channels) X(melodic_channels) \
 X(programs_used) X(shared_programs) X(tempo_events) X(tempo_fast) X(tempo_slow) \
 X(meter_events) X(unsupported_meter) X(non_quarter_meter) X(bends) X(bent_ons) \
 X(pedal_events) X(pedaled_ons) X(volume_events) X(muted_ons) X(bank_events) \
 X(sysex) X(raw_velocities) X(soft_ons) X(max_vel_ons) X(no_eot) X(trailing_bytes) X(resumed_status)

struct Stats {
#define FIELD(name) count name = 0;
    MIDI_FIELDS(FIELD)
#undef FIELD
};

extern "C" const char* midi_fields() {
#define FIELD(name) #name " "
    return MIDI_FIELDS(FIELD);
#undef FIELD
}

struct Channel {
    int program = 0, prior = -1, run = 0, changes = 0, active = 0;
    int volume = 100, expression = 127, bend = 8192, pedal = 0;
    bool configured = false;
    bool used[128] = {};
    // Count overlaps explicitly. Only measure durations for unambiguous pairs.
    int depth[128] = {};
    count start[128] = {};
};

struct Audit {
    Stats s;
    int uses[128] = {};
    bool velocities[128] = {};
    std::vector<uint64_t> onsets;

    void meta(Reader& r) {
        auto type = r.get();
        auto n = r.vlq();
        auto p = r.take(n);
        if (type == 0x51 && n == 3) {
            ++s.tempo_events;
            int us = (p[0] << 16) | (p[1] << 8) | p[2];
            s.tempo_fast += us < 250000; // >240 BPM or invalid zero
            s.tempo_slow += us > 2000000; // <30 BPM
        } else if (type == 0x58 && n >= 2) {
            ++s.meter_events;
            int a = p[0], b = p[1];
            s.non_quarter_meter += b != 2;
            s.unsupported_meter += !((b == 2 && a >= 1 && a <= 6) ||
                                       (b == 3 && (a == 3 || a == 6 || a == 12)));
        }
        if (type == 0x2f) {
            s.trailing_bytes += r.left;
            r.take(r.left);
        }
    }

    void control(Channel& c, int k, int v) {
        switch (k) {
            case 0: case 32: ++s.bank_events; break;
            case 7: c.volume = v; ++s.volume_events; break;
            case 11: c.expression = v; ++s.volume_events; break;
            case 64: c.pedal = v; ++s.pedal_events; break;
            case 121: c.pedal = 0; c.bend = 8192; c.expression = 127; break;
        }
    }

    void attack(Channel& c, bool drum, count t, int p, int v) {
        ++s.note_ons;
        velocities[v] = true;
        s.soft_ons += v < 16;
        s.max_vel_ons += v == 127;
        s.muted_ons += !c.expression || !c.volume;
        s.bent_ons += c.bend != 8192 && !drum;
        s.pedaled_ons += c.pedal >= 64 && !drum;
        s.last_attack = std::max(s.last_attack, t);
        count phase = (4 * t) % s.tpq;
        // Beyond 1/32 of a quarter from a 16th grid. Report only for /4 songs.
        s.off_grid += 8 * std::min(phase, s.tpq - phase) > s.tpq;
        if (c.prior < 0) {
            ++s.attack_channels;
            s.melodic_channels += !drum;
        }
        if (drum) {
            ++s.drum_ons;
            s.drum_oob += p < 27 || p > 88;
        } else {
            s.effect_ons += c.program >= 120;
            s.pitched_oob += p < 21 || p > 109;
            if (!c.used[c.program]) {
                ++uses[c.program];
                c.used[c.program] = true;
            }
            if (c.prior >= 0 && c.prior != c.program) {
                ++s.played_changes;
                ++c.changes;
                s.family_changes += c.program / 8 != c.prior / 8;
                s.short_runs += c.run <= 2;
                s.switched_held += c.active > 0;
                c.run = 0;
            }
        }
        ++c.run;
        c.prior = c.program;
        ++c.active;
        if (c.depth[p]++ == 0) c.start[p] = t;
        else {
            ++s.retriggers;
            c.start[p] = -1;
        }
        // 8 program bits, 7 pitch bits. At most 4 MB per file by default.
        if (uint64_t(t) >= (uint64_t(1) << 49)) throw Invalid{"tick_range"};
        onsets.push_back((uint64_t(t) << 15) | ((drum ? 128 : c.program) << 7) | p);
    }

    void release(Channel& c, count t, int p) {
        if (!c.depth[p]) { ++s.extra_offs; return; }
        --c.active;
        if (--c.depth[p] == 0 && c.start[p] >= 0) {
            count d = t - c.start[p];
            s.zero_length += !d;
            s.sub_grid += d * 4 < s.tpq;
            s.long_notes += d > 12 * s.tpq;
        }
    }

    void track(Reader r) {
        Channel channels[16];
        count t = 0;
        int running = 0;
        bool end = false, intervening_event = false;
        while (r.left) {
            t += r.vlq();
            int first = r.get();
            if (first == 0xff) {
                intervening_event = true;
                if (!r.left) throw Invalid{"truncated"};
                end = *r.p == 0x2f;
                meta(r);
                continue;
            }
            if (first == 0xf0 || first == 0xf7) {
                ++s.sysex;
                intervening_event = true;
                r.take(r.vlq());
                continue;
            }
            if (first >= 0xf0) throw Invalid{"system_status"};
            // Old sequencers sometimes keep the channel status across a meta
            // event. Flag this compatibility behavior instead of hiding it.
            if (first < 128 && intervening_event && running) ++s.resumed_status;
            intervening_event = false;
            if (first >= 128) running = first;
            if (!running) throw Invalid{"no_running_status"};
            int k = running >> 4;
            int a = first >= 128 ? r.data() : first;
            int b = (k == 12 || k == 13) ? 0 : r.data();
            Channel& c = channels[running & 15];
            bool drum = (running & 15) == 9;
            if (k == 12) {
                ++s.program_events;
                s.drum_program_events += drum;
                s.initial_programs += !c.configured && c.prior < 0;
                s.repeated_programs += c.configured && a == c.program;
                c.configured = true;
                c.program = a;
            } else if (k == 9 && b) attack(c, drum, t, a, b);
            else if (k == 8 || k == 9) release(c, t, a);
            else if (k == 11) control(c, a, b);
            else if (k == 14) { ++s.bends; c.bend = a + 128 * b; }
        }
        s.no_eot += !end;
        s.last_tick = std::max(s.last_tick, t);
        for (auto& c: channels) {
            s.peak_channel_changes = std::max(s.peak_channel_changes, count(c.changes));
            s.unpaired_ons += c.active;
        }
    }

    void run(Reader r) {
        auto h = r.chunk("MThd");
        s.format = h.number(2);
        s.tracks = h.number(2);
        s.tpq = h.number(2);
        if (s.format > 2 || !s.tracks) throw Invalid{"unsupported_format"};
        if (!s.tpq || s.tpq >= 32768) throw Invalid{"unsupported_division"};
        for (int i = 0; i < s.tracks; ++i) track(r.chunk("MTrk"));
        s.trailing_bytes += r.left;
        for (auto n: uses) {
            s.programs_used += n != 0;
            s.shared_programs += n > 1;
        }
        for (auto used: velocities) s.raw_velocities += used;
        std::sort(onsets.begin(), onsets.end());
        count size = 0;
        for (size_t i = 0; i < onsets.size(); ++i) {
            if (i && onsets[i] == onsets[i-1]) ++s.same_tick_duplicates;
            if (!i || (onsets[i] >> 15) != (onsets[i-1] >> 15)) size = 0;
            s.peak_raw_onset = std::max(s.peak_raw_onset, ++size);
        }
    }
};

extern "C" const char* midi_stats(const byte* data, size_t n, count* out, size_t capacity) {
    try {
        Audit audit;
        audit.run({data,n});
        size_t i = 0;
#define FIELD(name) if (i >= capacity) return "short_output"; out[i++] = audit.s.name;
        MIDI_FIELDS(FIELD)
#undef FIELD
        return i == capacity ? "" : "long_output";
    } catch (const Invalid& e) { return e.message; }
    catch (...) { return "resource_error"; }
}

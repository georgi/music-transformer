// Render the independent parts of a classical MIDI through FluidSynth in Node.
// JSON on stdin, stereo interleaved float32 samples on stdout.
const fs = require("node:fs");
const synth = require("js-synthesizer");
const lib = require("js-synthesizer/externals/libfluidsynth-2.4.6-with-libsndfile.js");
synth.Synthesizer.initializeWithFluidSynthModule(lib);

async function render() {
  const song = JSON.parse(fs.readFileSync(0, "utf8"));
  await synth.waitForReady();
  const eng = new synth.Synthesizer();
  eng.init(song.rate, {
    midiChannelCount: 64, initialGain: 0.3, polyphony: 384,
    reverbActive: true, reverbRoomSize: 0.54, reverbLevel: 0.32,
    chorusActive: false
  });
  const sf = fs.readFileSync(song.font);
  const id = await eng.loadSFont(sf.buffer.slice(sf.byteOffset, sf.byteOffset + sf.byteLength));
  const events = [];
  for (const [index, track] of song.tracks.entries()) {
    const channel = index + Math.floor(index / 15) + (index % 15 >= 9 ? 1 : 0);
    eng.midiProgramSelect(channel, id, 0, track.program);
    eng.midiControl(channel, 10, track.pan);
    for (const [start, end, pitch, velocity] of track.notes) {
      events.push([start, channel, pitch, velocity], [end, channel, pitch, 0]);
    }
  }
  events.sort((a,b) => a[0]-b[0] || a[3]-b[3]);
  const output = new Float32Array(song.frames * 2);
  const channels = [new Float32Array(512), new Float32Array(512)];
  let frame = 0;
  function until(stop) {
    stop = Math.min(stop, song.frames);
    while (frame < stop) {
      const n = Math.min(512, stop - frame);
      eng.render(n === 512 ? channels : channels.map(c => c.subarray(0,n)));
      for (let j = 0; j < n; ++j) {
        output[2*frame] = channels[0][j];
        output[2*frame+1] = channels[1][j];
        frame++;
      }
    }
  }
  for (const [at, channel, pitch, velocity] of events) {
    if (at >= song.frames) break;
    until(at);
    if (velocity) eng.midiNoteOn(channel, pitch, velocity);
    else eng.midiNoteOff(channel, pitch);
  }
  until(song.frames);
  eng.close();
  fs.writeFileSync(1, Buffer.from(output.buffer));
}
render().catch(e => { console.error(e); process.exitCode = 1; });

# Music Transformer improvements

- **Longer musical context.** Packing each note into one Transformer step raised the share of complete training songs that fit in 8,192 steps from **7.6% to 84.8%**.
- **Song structure.** The model can refer to earlier bars, distinguish a new song from a continuation, and generate an ending. We now test whether themes return after contrast and whether the music gets stuck in loops.
- **Training.** Colab CLI pretraining saves checkpoints, optimizer state and loss curves. Extending pretraining from 11,000 to 22,000 updates reduced validation loss from **5.57 to 3.23 bits per note**. Test loss reached **3.33**, still behind REMI’s estimated **2.72**.

[Research and measurement details](song-structure.md)

[Detailed architecture](architecture.md)

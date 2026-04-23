from generation.inference import TransformerGenerator

gen = TransformerGenerator()
gen.generate(num_samples=1, length=128, temperature=0.8, top_k=30, output_path='outputs/generated_midis/transformer_demo')
print('Generated 1 MIDI sample(s)')
print('Saved to outputs/generated_midis/transformer_demo/')

"""Naive seeds: an open 7B model answers disguised versions of the problem, so it cannot fall back on imaging knowledge.
Method adapted from arXiv 2611.11725 (naive model proposes, stronger mentor refines without replacing the idea). Here ignorance comes from
hiding the domain instead of retraining, and ideas are judged by simulation instead of a language-model score.
preregistration: results/10_PREREGISTRATION.md ; output: ideas/naive_seeds.jsonl"""
import json, os, sys, time
MODEL, N = 'allenai/Olmo-3-7B-Instruct', 32
MIN_DISTINCT = .5   # pass/void rule: fewer distinct openings than this means the sampler collapsed
RULE = ' Give me ONE concrete invention, not a list. Say what is done, in what order, and why it would work. At most 120 words.'
JARS = ('I have many sealed jars of soup. Every cook uses a different recipe, so the jars differ from each other much more than the thing I am looking for. '
        'In some jars somebody stirred in a little of a second soup, unevenly, so some spots have more of it than others. I may not open the jars. '
        'I can only shake a jar in any rhythm I like and then hear one short hum from each of a few hundred tiny spots inside it. The hums are noisy and I have only forty shakes. ')
MAZE = ('Thousands of blindfolded people wander around inside a building I cannot enter. The building is full of small rooms with leaky doors, and corridors between them. '
        'Whenever I blow a whistle, every person turns a dial they carry, by an amount that depends on where they are standing at that moment; I can blow the whistle in any pattern, loud, soft or reversed. '
        'Some of the walls are sticky and slowly change how loudly a person can answer. At the end I only learn how well all the dials still agree. '
        'Every building has different corridors, doors and stickiness, and that difference is bigger than what I want to know. ')
Q = {'jars': JARS+'Help me invent a way to tell which jars contain the second soup.',
     'jars_overlooked': JARS+'People have tried ever cleverer shaking rhythms and none of them helped much. Which overlooked source of information could I use instead? Help me invent a way to use it.',
     'maze': MAZE+'Help me invent a whistle pattern, or another trick, that tells me whether the rooms are slightly smaller than usual in this building.'}
MRI = {'jars': 'I have MRI scans of many patients. Tissue differs between patients much more than the effect I am looking for. In some lesions a small amount of residual tumour is unevenly mixed into benign tissue. I can program any pulse sequence, get a noisy signal from a few hundred voxels per lesion, and have only forty excitations. Help me invent a way to tell which lesions contain tumour.',
       'jars_overlooked': 'I have MRI scans of many patients. Tissue differs between patients much more than the effect I am looking for. In some lesions a small amount of residual tumour is unevenly mixed into benign tissue. I can program any pulse sequence, get a noisy signal from a few hundred voxels per lesion, and have only forty excitations. Ever cleverer sequences have not helped much. Which overlooked source of information could I use instead? Help me invent a way to use it.',
       'maze': 'Water diffuses among cells with permeable membranes and extracellular space, and I can apply any gradient waveform and saturate macromolecules. I only measure the MRI signal. Tissue differs between patients more than the effect I want. Help me invent an MRI pulse sequence or another trick that tells me whether the cells are slightly smaller than usual in this patient.'}


def main():
    import torch; from transformers import AutoModelForCausalLM, AutoTokenizer
    out = sys.argv[1]; assert not os.path.exists(out), 'seeds already drawn'; torch.set_num_threads(1); t0 = time.time(); tok = AutoTokenizer.from_pretrained(MODEL); lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to('cuda').eval(); print('loaded', round(time.time()-t0), flush=True); rows = []
    for arm, qs in (('naive', Q), ('informed', MRI)):
        for name, q in qs.items():
            x = tok.apply_chat_template([dict(role='user', content=q+RULE)], add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda'); torch.manual_seed(len(rows)); y = lm.generate(**x, do_sample=True, temperature=1., top_p=.95, max_new_tokens=260, num_return_sequences=N)
            rows += [dict(arm=arm, puzzle=name, seed=i, text=tok.decode(v[x['input_ids'].shape[1]:], skip_special_tokens=True).strip()) for i, v in enumerate(y)]; print(round(time.time()-t0), arm, name, flush=True)
    distinct = len({r['text'][:60] for r in rows})/len(rows)
    if distinct < MIN_DISTINCT: print('VOID', distinct); sys.exit(1)
    with open(out, 'w') as f: f.writelines(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    print('pass', distinct, flush=True)
if __name__ == '__main__': main()

"""Any-species annotation: resolve a species name to a detectable kind and check whole tracks with BioCLIP.

"clownfish", "moorish idol" or "Amphiprion ocellaris" cannot be detected directly - Grounding DINO knows broad
words ("fish") but not fine-grained species. The species path therefore:
  1. resolves the name to a broad kind with BioCLIP's text encoder (fish, bird, insect, animal ...), or decides
     it is not a species at all ("top hat") and leaves the prompt unchanged;
  2. tracks every object of that kind (pass 1 of the self-correcting pipeline);
  3. checks each whole track: BioCLIP scores crops from several frames against the requested species and a list
     of other species of the same kind; the track is kept if the requested species wins on most crops.

BioCLIP (imageomics/bioclip, MIT) is a CLIP ViT-B/16 trained on the TreeOfLife-10M dataset; it understands
common and scientific names. Loaded lazily, only when a species prompt is used.
"""
from pathlib import Path

import numpy as np

from .cli_common import HUB

BIOCLIP_REPO = 'imageomics/bioclip'
# Words the detector already handles: never treated as species (COCO classes and common broad animal words).
GENERIC = {
    'person', 'man', 'woman', 'child', 'people', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase',
    'frisbee', 'skis', 'snowboard', 'ball', 'kite', 'skateboard', 'surfboard', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog',
    'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush', 'fish', 'animal', 'shark', 'ray',
    'turtle', 'crab', 'jellyfish', 'starfish', 'octopus', 'squid', 'shrimp', 'insect', 'butterfly', 'bee', 'spider',
    'snake', 'lizard', 'frog', 'monkey', 'deer', 'rabbit', 'duck', 'chicken', 'penguin', 'hippopotamus', 'lion',
    'tiger', 'koi', 'goldfish', 'object', 'container', 'can', 'pipe', 'toy', 'statue', 'rock', 'plant', 'tree',
}
# Broad kinds the detector can find, with BioCLIP text descriptions.
KINDS = {'fish': 'a fish', 'bird': 'a bird', 'insect': 'an insect', 'animal': 'a mammal',
         'reptile': 'a reptile', 'frog': 'an amphibian', 'crab': 'a crustacean', 'jellyfish': 'a jellyfish'}
DETECT_AS = {'reptile': 'animal'}
NOT_SPECIES = ['a man-made object', 'a tool', 'a vehicle', 'furniture', 'clothing', 'food', 'a building',
               'a piece of equipment', 'a toy', 'a container']
# Other species of the same kind, for the track-level check (common aquarium, reef, pond and wild species).
CONTRAST = {
    'fish': ['clownfish', 'blue tang', 'yellow tang', 'moorish idol', 'sergeant major', 'lionfish', 'angelfish',
             'butterflyfish', 'parrotfish', 'grouper', 'snapper', 'damselfish', 'triggerfish', 'pufferfish',
             'porcupinefish', 'surgeonfish', 'wrasse', 'goby', 'blenny', 'barracuda', 'tuna', 'mackerel', 'sardine',
             'salmon', 'trout', 'carp', 'koi', 'goldfish', 'guppy', 'betta', 'tetra', 'cichlid', 'catfish', 'pike',
             'perch', 'bass', 'eel', 'moray eel', 'stingray', 'manta ray', 'shark', 'seahorse', 'pipefish',
             'cornetfish', 'trumpetfish', 'flounder', 'boxfish', 'filefish', 'fusilier', 'batfish', 'seabream',
             'mullet', 'gar', 'sunfish', 'cowfish', 'hawkfish', 'cardinalfish', 'anthias', 'hogfish', 'tilapia'],
    'bird': ['sparrow', 'pigeon', 'crow', 'eagle', 'hawk', 'owl', 'parrot', 'duck', 'goose', 'swan', 'heron',
             'flamingo', 'penguin', 'seagull', 'pelican', 'robin', 'hummingbird', 'kingfisher', 'woodpecker',
             'peacock', 'ostrich', 'chicken', 'turkey', 'finch', 'magpie'],
    'animal': ['dog', 'cat', 'horse', 'cow', 'sheep', 'goat', 'pig', 'deer', 'zebra', 'giraffe', 'elephant',
               'lion', 'tiger', 'leopard', 'cheetah', 'bear', 'wolf', 'fox', 'monkey', 'gorilla', 'hippopotamus',
               'rhinoceros', 'kangaroo', 'rabbit', 'squirrel', 'antelope', 'buffalo', 'camel', 'seal', 'dolphin'],
    'insect': ['honeybee', 'bumblebee', 'wasp', 'ant', 'housefly', 'mosquito', 'monarch butterfly', 'moth',
               'dragonfly', 'ladybug', 'grasshopper', 'beetle', 'cockroach', 'cricket', 'mantis'],
    'reptile': ['crocodile', 'alligator', 'iguana', 'gecko', 'chameleon', 'monitor lizard', 'python', 'cobra',
                'sea turtle', 'tortoise'],
    'frog': ['bullfrog', 'tree frog', 'toad', 'salamander', 'newt'],
    'crab': ['blue crab', 'hermit crab', 'lobster', 'shrimp', 'crayfish'],
    'jellyfish': ['moon jellyfish', 'box jellyfish', 'lion\'s mane jellyfish', 'comb jelly'],
}


class SpeciesModel:
    """BioCLIP image/text encoder (lazy, cached in .models/hub like the other models)."""

    def __init__(self, device='cuda', cache_dir=HUB, offline=False):
        import open_clip
        import torch
        folder = Path(cache_dir) / BIOCLIP_REPO.replace('/', '--')
        weights = folder / 'open_clip_pytorch_model.bin'
        if not weights.exists():
            if offline:
                raise RuntimeError('BioCLIP is not downloaded yet. Run once with internet access.')
            from huggingface_hub import snapshot_download
            print('[species] Downloading BioCLIP (first use only)...', flush=True)
            snapshot_download(BIOCLIP_REPO, local_dir=str(folder),
                              allow_patterns=['open_clip_config.json', 'open_clip_pytorch_model.bin'])
        self.torch = torch
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained=str(weights))
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer('ViT-B-16')
        self._text = {}

    def text(self, phrases):
        missing = [p for p in phrases if p not in self._text]
        if missing:
            tokens = self.tokenizer([f'a photo of {p}.' if not p.startswith(('a ', 'an ')) else f'a photo of {p}.'
                                     for p in missing]).to(self.device)
            with self.torch.inference_mode():
                feats = self.model.encode_text(tokens).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            for p, f in zip(missing, feats):
                self._text[p] = f
        return self.torch.stack([self._text[p] for p in phrases])

    def image(self, crops):
        pixels = self.torch.stack([self.preprocess(c) for c in crops]).to(self.device)
        with self.torch.inference_mode():
            feats = self.model.encode_image(pixels).float()
        return feats / feats.norm(dim=-1, keepdim=True)

    def probabilities(self, crops, labels):
        """Softmax over labels for each crop (BioCLIP logit scale)."""
        logits = self.model.logit_scale.exp() * self.image(crops) @ self.text(labels).T
        return logits.softmax(-1).cpu().numpy()


# Words that reveal the kind. CLIP-style text-to-text similarity proved unreliable for this (it mapped
# "clownfish" and "bald eagle" alike to "jellyfish"), so the kind comes from this transparent word list.
KIND_WORDS = {
    'jellyfish': ['jellyfish', 'jelly'],
    'crab': ['crab', 'lobster', 'shrimp', 'prawn', 'crayfish', 'krill'],
    'fish': ['fish', 'shark', 'ray', 'eel', 'tang', 'idol', 'snapper', 'grouper', 'wrasse', 'goby', 'blenny', 'bass',
             'trout', 'salmon', 'carp', 'koi', 'cichlid', 'tetra', 'guppy', 'molly', 'platy', 'seahorse', 'barracuda',
             'tuna', 'mackerel', 'sardine', 'anchovy', 'herring', 'cod', 'perch', 'pike', 'gar', 'minnow', 'betta',
             'oscar', 'discus', 'arowana', 'pleco', 'loach', 'danio', 'rasbora', 'barb', 'gourami', 'damsel',
             'fusilier', 'sergeant', 'major', 'anthias', 'seabream', 'bream', 'mullet', 'sole', 'halibut', 'tilapia',
             'chromis', 'dottyback', 'basslet', 'sweetlips', 'emperor', 'jack', 'trevally', 'snook', 'drum', 'grunt'],
    'bird': ['bird', 'eagle', 'hawk', 'falcon', 'owl', 'sparrow', 'finch', 'duck', 'gull', 'heron', 'egret', 'parrot',
             'pigeon', 'dove', 'crow', 'raven', 'swan', 'goose', 'penguin', 'pelican', 'robin', 'warbler', 'wren',
             'kingfisher', 'woodpecker', 'hummingbird', 'flamingo', 'stork', 'crane', 'vulture', 'peacock', 'magpie',
             'jay', 'tit', 'swallow', 'cormorant', 'puffin', 'ostrich', 'emu'],
    'insect': ['butterfly', 'moth', 'bee', 'wasp', 'ant', 'beetle', 'fly', 'dragonfly', 'damselfly', 'ladybug',
               'grasshopper', 'cricket', 'mantis', 'cicada', 'bug', 'mosquito', 'cockroach', 'termite'],
    'reptile': ['turtle', 'tortoise', 'lizard', 'snake', 'gecko', 'iguana', 'crocodile', 'alligator', 'python',
                'cobra', 'viper', 'chameleon', 'monitor', 'skink', 'tegu'],
    'frog': ['frog', 'toad', 'salamander', 'newt', 'axolotl'],
    'animal': ['zebra', 'panda', 'bear', 'deer', 'fox', 'wolf', 'monkey', 'ape', 'gorilla', 'chimpanzee', 'whale',
               'dolphin', 'seal', 'otter', 'lion', 'tiger', 'leopard', 'cheetah', 'jaguar', 'antelope', 'gazelle',
               'giraffe', 'elephant', 'rhinoceros', 'hippopotamus', 'buffalo', 'bison', 'moose', 'elk', 'goat',
               'squirrel', 'rabbit', 'hare', 'kangaroo', 'koala', 'raccoon', 'badger', 'hedgehog', 'bat', 'mouse',
               'rat', 'camel', 'llama', 'horse', 'pony', 'donkey', 'cattle', 'cow', 'sheep', 'pig', 'boar', 'cat',
               'dog', 'puppy', 'kitten', 'mammal', 'meerkat', 'lemur', 'sloth', 'armadillo', 'walrus', 'manatee'],
}


def resolve(name, model=None):
    """Broad detectable kind for a species name, or None for generic names and names that are not species.
    The last word decides first ("spotted eagle ray" is a fish, not a bird)."""
    name = name.strip().lower()
    if name in GENERIC:
        return None
    words = name.replace('-', ' ').split()
    for kind, others in CONTRAST.items():
        if name in others:
            return DETECT_AS.get(kind, kind)

    def kind_of(word):
        for kind, keys in KIND_WORDS.items():
            if word in keys or (kind == 'fish' and word.endswith('fish') and word not in ('jellyfish', 'starfish')):
                return kind
        return None

    for word in [words[-1]] + words[:-1]:
        kind = kind_of(word)
        if kind:
            return DETECT_AS.get(kind, kind)
    return None


def species_of(query):
    """(species name, detectable kind) for a parsed request, or None for an ordinary request. Colour words the
    parser split off are part of many species names ("yellow tang", "green sea turtle"), so they are joined back."""
    kind = resolve(query.object_name)
    if kind is None:
        return None
    name = ' '.join(list(query.colors) + [query.object_name]) if query.colors else query.object_name
    return name, kind


_MODEL = {}


def species_model(device):
    if device not in _MODEL:
        _MODEL[device] = SpeciesModel(device)
    return _MODEL[device]


def contrast_set(name, kind):
    """The requested species plus other species of the same kind (excluding the name itself)."""
    name = name.strip().lower()
    others = [s for s in CONTRAST.get(kind, CONTRAST['fish']) if s != name and s not in name and name not in s]
    return [name] + others


class ClipSpecies:
    """The annotator's general CLIP model as a species scorer (same interface as SpeciesModel)."""

    def __init__(self, engine):
        self.engine = engine

    def probabilities(self, crops, labels):
        import torch
        e = self.engine
        text = e.clip_processor(text=[f'a photo of a {l}.' for l in labels], return_tensors='pt',
                                padding=True).to(e.device)
        pixels = e.clip_processor(images=crops, return_tensors='pt').to(e.device)
        with torch.inference_mode():
            t = e.clip.get_text_features(**text)
            i = e.clip.get_image_features(**pixels)
        t, i = t / t.norm(dim=-1, keepdim=True), i / i.norm(dim=-1, keepdim=True)
        return (e.clip.logit_scale.exp() * i @ t.T).softmax(-1).cpu().numpy()


def scorer(engine, backend='clip'):
    """Species scorer: 'clip' (default - chosen on the dev half of the species evaluation) or 'bioclip'."""
    return species_model(engine.device) if backend == 'bioclip' else ClipSpecies(engine)


def track_species_score(model, crops, name, kind):
    """(median rank of the requested species among its kind's species over the crops (1 = first), its mean
    probability). A track is accepted when the median rank is within the top k."""
    if not crops:
        return float('inf'), 0.0
    probs = model.probabilities(crops, contrast_set(name, kind))
    ranks = [(row > row[0]).sum() + 1 for row in probs]
    return float(np.median(ranks)), float(probs[:, 0].mean())

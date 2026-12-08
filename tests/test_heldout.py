import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from equipment_fitter.data import frame, load_dataset, rgba, target_fingerprint
from equipment_fitter.fixture import create_fixture
from equipment_fitter.heldout import evaluate_protocol, validate_protocol
from equipment_fitter.model import CanonicalTransfer, EquipmentUNet


def frozen_fixture(tmp_path):
    full = create_fixture(tmp_path / 'data')
    doc = json.loads(full.read_text())
    dev = full.parent / 'dev.json'
    test = full.parent / 'test.json'
    dev.write_text(json.dumps({**doc, 'samples': [s for s in doc['samples'] if s['split'] == 'train']}))
    test.write_text(json.dumps({**doc, 'samples': [{**s, 'split': 'test'} for s in doc['samples'] if s['split'] == 'val']}))
    fingerprint = load_dataset(dev)[1]['fingerprint']
    checkpoint = tmp_path / 'last.pt'
    torch.save({'format_version': 1, 'input_contract': 'aligned-reference-rgba-v1',
                'config': {'width': 4, 'seed': 42}, 'step': 1, 'frame_size': doc['frame_size'],
                'dataset_fingerprint': fingerprint, 'model': EquipmentUNet(4).state_dict()}, checkpoint)
    return {'development_manifest': str(dev), 'test_manifest': str(test),
            'development_fingerprint': fingerprint, 'test_fingerprint': load_dataset(test)[1]['fingerprint'],
            'checkpoints': [{'name': 'unet-42', 'path': str(checkpoint), 'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                             'architecture': 'unet', 'seed': 42, 'step': 1}]}


def test_frozen_export_scores_exclude_reference_and_preserve_checkpoint(tmp_path):
    p = frozen_fixture(tmp_path)
    test_path = Path(p['test_manifest'])
    document = json.loads(test_path.read_text())
    sample = document['samples'][0]
    equipment_path = test_path.parent / sample['equipment']
    equipment = rgba(equipment_path)
    reference = frame(equipment, sample, sample['reference_frame'], document['frame_size'])
    reference.putpixel((0, 0), (12, 34, 56, 0))
    equipment.paste(reference, tuple(sample['frames'][1]['xy']))
    equipment.save(equipment_path)
    report = load_dataset(test_path)[1]
    assert report['reference_duplicate_frames']['test'] == 1
    p['test_fingerprint'] = report['fingerprint']

    path = tmp_path / 'protocol.json'
    path.write_text(json.dumps(p))
    result = evaluate_protocol(path, tmp_path / 'out')
    assert result['results'][0]['metrics']['model']['frames'] == 2
    assert (tmp_path / 'out/unet-42/previews/glove-2.png').exists()
    assert result['results'][0]['metrics']['empty']['alpha_iou'] == 0
    validate_protocol(p)  # Checkpoint remains unchanged after inference.


def test_rejects_hash_and_split_tampering_before_inference(tmp_path):
    p = frozen_fixture(tmp_path)
    p['checkpoints'][0]['sha256'] = 'bad'
    with pytest.raises(ValueError, match='hash mismatch'):
        validate_protocol(p)
    p['test_fingerprint'] = 'bad'
    with pytest.raises(ValueError, match='fingerprint mismatch'):
        validate_protocol(p)


def test_rejects_design_family_overlap(tmp_path):
    p = frozen_fixture(tmp_path)
    path = Path(p['test_manifest'])
    test = json.loads(path.read_text())
    dev = json.loads(Path(p['development_manifest']).read_text())
    test['samples'][0]['design_id'] = dev['samples'][0]['design_id']
    path.write_text(json.dumps(test))
    p['test_fingerprint'] = load_dataset(path)[1]['fingerprint']
    with pytest.raises(ValueError, match='family overlap'):
        validate_protocol(p)


def test_external_holdout_requires_canonical_checkpoint_and_reports_source(tmp_path):
    protocol = frozen_fixture(tmp_path)
    test_path = Path(protocol['test_manifest'])
    document = json.loads(test_path.read_text())
    sample = document['samples'][0]
    reference = Image.new('RGBA', tuple(document['frame_size']))
    reference.paste((50, 250, 10, 255), (3, 3, 7, 9))
    reference_path = test_path.parent / 'reference.png'
    reference.save(reference_path)
    sample['reference'] = {'kind': 'separately_authored', 'image': 'reference.png', 'provenance': 'review.json'}
    (test_path.parent / 'review.json').write_text(json.dumps({
        'creator': 'fixture', 'source': 'fixture', 'rights': 'fixture', 'design_description': 'fixture',
        'method': 'human_drawn', 'image_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'target_design_id': sample['design_id'],
        'target_fingerprint': target_fingerprint(test_path.parent, sample, document['frame_size']),
        'pairing_review': {'status': 'accepted', 'reviewer': 'fixture', 'notes': 'Synthetic regression test'},
    }))
    test_path.write_text(json.dumps(document))
    protocol['test_fingerprint'] = load_dataset(test_path)[1]['fingerprint']
    protocol_path = tmp_path / 'protocol.json'
    protocol_path.write_text(json.dumps(protocol))
    output = tmp_path / 'out'
    with pytest.raises(ValueError, match='require canonical checkpoints'):
        evaluate_protocol(protocol_path, output)
    assert not output.exists()

    entry = protocol['checkpoints'][0]
    checkpoint_path = Path(entry['path'])
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint['config'].update(architecture='canonical_transfer', attachment='none')
    checkpoint.update(model=CanonicalTransfer(4).state_dict(), input_contract='canonical-footwear-rgba-v1')
    torch.save(checkpoint, checkpoint_path)
    entry.update(architecture='canonical_transfer', sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())
    protocol_path.write_text(json.dumps(protocol))
    report = evaluate_protocol(protocol_path, output)
    assert report['reference_sources'] == {sample['id']: 'separately_authored'}

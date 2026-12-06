"""One business-answer implementation shared by development and future runtime."""
import numpy as np

from color_experiments_localize import colorize
from mps_predict import validate_color_config
from tax_captcha import MODES


def masked_is_eligible(masked):
    return bool(masked.get('mask_present',True) and masked.get('status')!='no_valid_path')


def calibrate_business_train(images,target_colors,full_predictions,masked_predictions,truths,*,splits,localization_grid=None):
    from color_experiments_generic import calibrate_train
    eligible=[masked_is_eligible(masked) for masked in masked_predictions]
    fit=calibrate_train(images,target_colors,full_predictions,masked_predictions,truths,
        splits=splits,localization_grid=localization_grid,masked_eligibility=eligible)
    fit['masked_eligible_n']=sum(eligible)
    return fit


def build_business_result(image, full, masked, target_mode, color_config, sources=None):
    if target_mode not in MODES:
        raise ValueError('Unsupported target mode')
    config=validate_color_config(color_config)
    colors=colorize(image,full['spans'],**config['localization'])
    if target_mode=='all':
        localized=answer=full['text'];confidence=full['confidence'];view='full';masked=None
    else:
        if masked is None:
            raise ValueError('Color question requires masked-view evidence')
        selected=[s for s,c in zip(full['spans'],colors) if c==target_mode]
        localized=''.join(s['text'] for s in selected)
        confidence=float(np.mean([s['confidence'] for s in selected])) if selected else full['confidence']
        use_mask=(masked_is_eligible(masked)
                  and masked['confidence']-confidence>config['thresholds'][target_mode])
        answer=masked['text'] if use_mask else localized
        view='masked' if use_mask else 'localized_full'
    return dict(version='2.0',full_text=full['text'],full_colors=colors,
        full_characters=[dict(s,color=c) for s,c in zip(full['spans'],colors)],
        target_mode=target_mode,target_color=target_mode,answer=answer,
        status='suggested' if answer else 'needs_review',selected_view=view,
        evidence=dict(full=full,masked=masked,localized_answer=localized,localized_confidence=confidence),
        sources={} if sources is None else dict(sources),
        confidence_semantics='Model emission scores are not calibrated correctness probabilities.')

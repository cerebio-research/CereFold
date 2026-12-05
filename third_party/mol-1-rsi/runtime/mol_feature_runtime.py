def install():
    from mol.data.template.template_utils import TemplateHitFeaturizer
    from mol.data.template.template_featurizer import InferenceTemplateFeaturizer
    from .mol_template_methods import parse_json_templates, make_template_feature
    TemplateHitFeaturizer.parse_json_templates = parse_json_templates
    InferenceTemplateFeaturizer.make_template_feature = staticmethod(make_template_feature)

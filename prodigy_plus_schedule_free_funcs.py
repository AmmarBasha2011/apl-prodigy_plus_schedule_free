"""مولّد تلقائياً — مكتبة prodigy_plus_schedule_free لـ APL.

مكتبة prodigyplus للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية prodigyplus، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

PRODIGY_PLUS_SCHEDULE_FREE_FUNCS = {
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_ترين": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.train",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_حدّث_بارامس": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.update_params",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_ستيب_بارام": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.step_param",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_ستيب_بارام_بروديجي": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.step_param_prodigy",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_ستيب_بارام_ستشيدوليفري": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.step_param_schedulefree",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_ضبط_ترين_نمط": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.set_train_mode",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_يفال": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.eval",
    "بروديجيبلوس_بروديجي_زائد_ستشيدوليفري_بروديجي_زائد_ستشيدول_فري_ينيتياليس_حالة": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree.initialise_state",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير": "prodigyplus.core_optimiser.CoreOptimiser",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_انسخ_ستوتشاستيك": "prodigyplus.core_optimiser.CoreOptimiser.copy_stochastic_",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_تري_هوك_كوهيا_فب": "prodigyplus.core_optimiser.CoreOptimiser.try_hook_kohya_fbp",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_تري_ونهوك_كوهيا_فب": "prodigyplus.core_optimiser.CoreOptimiser.try_unhook_kohya_fbp",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ترين": "prodigyplus.core_optimiser.CoreOptimiser.train",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_انحياز_كوريكتيون": "prodigyplus.core_optimiser.CoreOptimiser.get_bias_correction",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_بيتاس": "prodigyplus.core_optimiser.CoreOptimiser.get_betas",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_دلر": "prodigyplus.core_optimiser.CoreOptimiser.get_dlr",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_دينوم": "prodigyplus.core_optimiser.CoreOptimiser.get_denom",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_رمس": "prodigyplus.core_optimiser.CoreOptimiser.get_rms",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_رونينج_قيم_فور_جمّع": "prodigyplus.core_optimiser.CoreOptimiser.get_running_values_for_group",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_مشرّح_تينسور": "prodigyplus.core_optimiser.CoreOptimiser.get_sliced_tensor",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_جلب_ويغت_ديكي": "prodigyplus.core_optimiser.CoreOptimiser.get_weight_decay",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_حدّث": "prodigyplus.core_optimiser.CoreOptimiser.update_",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_حدّث_أول_مومينت": "prodigyplus.core_optimiser.CoreOptimiser.update_first_moment",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_حدّث_بروديجي": "prodigyplus.core_optimiser.CoreOptimiser.update_prodigy",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_حدّث_ثانية_مومينت": "prodigyplus.core_optimiser.CoreOptimiser.update_second_moment",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_حدّث_د_إحصاءات_اند_ريسيت": "prodigyplus.core_optimiser.CoreOptimiser.update_d_stats_and_reset",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_رمس_كليب": "prodigyplus.core_optimiser.CoreOptimiser.rms_clip_",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ستيب": "prodigyplus.core_optimiser.CoreOptimiser.step",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ستيب_بارام": "prodigyplus.core_optimiser.CoreOptimiser.step_param",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ستيب_باراميتير": "prodigyplus.core_optimiser.CoreOptimiser.step_parameter",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_سجل": "prodigyplus.core_optimiser.CoreOptimiser.log",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_سمارت_انسخ": "prodigyplus.core_optimiser.CoreOptimiser.smart_copy",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_سوبورتس_فوسيد_باك_باس": "prodigyplus.core_optimiser.CoreOptimiser.supports_fused_back_pass",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_عند_بدء_ستيب": "prodigyplus.core_optimiser.CoreOptimiser.on_start_step",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_عند_نهاية_ستيب": "prodigyplus.core_optimiser.CoreOptimiser.on_end_step",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_فاكتوريد_ديمس": "prodigyplus.core_optimiser.CoreOptimiser.factored_dims",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_كالكولات_د": "prodigyplus.core_optimiser.CoreOptimiser.calculate_d",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ورثوجراد": "prodigyplus.core_optimiser.CoreOptimiser.orthograd_",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_يفال": "prodigyplus.core_optimiser.CoreOptimiser.eval",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ينيتياليس_حالة": "prodigyplus.core_optimiser.CoreOptimiser.initialise_state",
    "بروديجيبلوس_كور_وبتيميسير_كور_وبتيميسير_ينيتياليس_حالة_ينتيرنال": "prodigyplus.core_optimiser.CoreOptimiser.initialise_state_internal",
}

PRODIGY_PLUS_SCHEDULE_FREE_CONSTS = {
}

IMPORT_MODULES = ['prodigyplus', 'prodigyplus.core_optimiser', 'prodigyplus.prodigy_plus_schedulefree']
IMPORT_CHECK = r"(?<![\w.])(?:prodigyplus)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

PRODIGY_PLUS_SCHEDULE_FREE_HELP = [
    "# prodigy_plus_schedule_free - مكتبة prodigyplus للغة APL",
]

_PRODIGY_PLUS_SCHEDULE_FREE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _prodigy_plus_schedule_free_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in PRODIGY_PLUS_SCHEDULE_FREE_CONSTS:
        return PRODIGY_PLUS_SCHEDULE_FREE_CONSTS[word]
    if word in PRODIGY_PLUS_SCHEDULE_FREE_FUNCS:
        return PRODIGY_PLUS_SCHEDULE_FREE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def PRODIGY_PLUS_SCHEDULE_FREE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _PRODIGY_PLUS_SCHEDULE_FREE_TOKEN.sub(_prodigy_plus_schedule_free_replace, text)

"""Tk application for the Beamline Workbench."""

from __future__ import annotations

from beamline_core import theme as paint
import contextlib
import copy as _preview_copy
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import asdict

# ============================================================================
# Evidence-based assistant and exact-RAY constrained optimization interface.
# Network/model calls are explicit, cancellable display jobs, never scan control.
# ============================================================================
from datetime import datetime as _ai_datetime
from pathlib import Path
from urllib.parse import urlsplit as _ai_urlsplit

import numpy as np
from beamline_core.plot_theme import Figure, map_cmap, map_control, set_map_palette, MAP_PALETTES

from beamline_core.workspace_navigation import WorkspaceNavigation
from beamline_core.working_point import ScanContext, WorkingPointMixin
from beamline_core.thermal_comparison import MIN_WIDTH_EFFECTIVE_SAMPLES
from beamline_core import contamination, energy_precision, misalignment, rml_editing
from beamline_core.absorption_edges import show_edge_guides
from beamline_core.beamline_library import (
    find_beamline_variant,
    load_beamline_library,
    rml_path_key,
    save_beamline_library,
)
from beamline_core.configuration import (
    _CONFIG_LABELS,
    DEFAULT_CONFIG,
    DEFAULT_PGM_C_STEP,
    PARAMETER_SCHEMA,
    _as_sequence,
    c_factors_from_range,
    load_config,
    resolve_rml_path,
    save_config,
    validate_config,
)
from beamline_core.gap_tuning import BLUE_50, BRILLIANCE, CUSTOM, ON_AXIS, PEAK, PRESETS, SLIT_FLUX
from beamline_core.cooling import (
    _cooling_fem,
    _validate_cooling_inputs,
    create_cooling_figure,
    export_rayui_surface,
)
from beamline_core.csv_export import csv_table
from beamline_core.csv_plot import export_plot_csv
from beamline_core.file_dialogs import ask_directory, ask_open_file, ask_save_file
from beamline_core.history import (
    HistorySize,
    delete_history_result,
    format_history_size,
    history_result_sizes,
    history_rml_document,
    index_history,
    measure_history_targets,
    plan_history_deletions,
)
from beamline_core.json_io import _atomic_json
from beamline_core.map_refinement import REFINEMENT_LEVELS
from beamline_core.misalignment_plot import MisalignmentFootprintPlot, MisalignmentPlot
from beamline_core.results import (
    central_cone_profile,
    DERIVED_MAP_FIELDS,
    RESULT_FIELDS,
    _energy_only_result,
    _on_bragg_result,
    _safe_stem,
    load_cooling_result,
    load_result,
    save_cooling_result,
    statistics_rows,
)
from beamline_core.rml import (
    _layout_parameters,
    _layout_scalar,
    attach_result_rml,
    find_result_rml,
    inspect_pgm_controls,
    inspect_rml,
    resolve_pgm_controls,
    saved_thermal_openings,
)
from beamline_core.runtime import (
    WORKBENCH_ENTRY,
    CalculationCancelled,
    workbench_command,
    worker_environment,
)
from beamline_core.schematic import build_schematic_figure
from beamline_core.source_physics import (
    _sr_source_name,
    _sr_tune,
    source_physical_rows,
    source_has_kim_reference,
    source_radiation_parameters,
)
from beamline_core.thermal_comparison import (
    COMPARISON_OVERVIEW,
    COMPARISON_VIEWS,
    MAX_COMPARISON_ENERGIES,
    comparison_energies,
    comparison_figure,
)
from beamline_core.thermal_materials import THERMAL_MATERIALS
from beamline_core.thermal_profile import OpticProfile, mechanical_profile
from beamline_core.thermal_scan import (
    BRAGG_LOAD_VIEW,
    POWER_FOOTPRINTS_VIEW,
    SCAN_DEFAULTS,
    TEMPERATURE_HOTSPOT_VIEW,
    TRANSIENT_PREVIEW_VIEWS,
    create_bragg_point_figure,
    create_transient_figure,
    create_transient_preview_figure,
    prehold_duration,
    scan_grid,
    transient_preview_views,
    transient_stages,
    transient_views,
)
from beamline_core.version import APP_VERSION, BASE_DIR, SCRIPT_VERSION
from beamline_core.ray_paths import resolve_rayui_executable
from beamline_core.workbench_engine import (
    _require_comparison_gap,
    _BRAGG_CURVE_VIEW,
    _BROADBAND_WINDOWS,
    _FOOTPRINT_VIEW,
    _HEAT_COUNTS,
    _HEAT_GRID_DIVISIONS,
    _HEAT_INDEPENDENT,
    _HEAT_PEAK_REL_SE,
    _HEAT_PEAK_SUPPORT,
    _HEAT_QUANTITIES,
    _HEAT_RAW_AUTO,
    _HEAT_REFLECTORS,
    _HEAT_SAMPLING_HELP,
    _HEAT_SMOOTH,
    _HEAT_TUNE_ENERGY,
    _HEAT_TUNE_K,
    _SCAN_ENGINE_HELP,
    _SCAN_INTERNAL,
    _SCAN_RAY,
    _THERMAL_BATCH_STAGE,
    _TRANSMISSION_C_VIEW,
    _WEIGHTED_FOOTPRINT_VIEW,
    FIELD_SPECS,
    PLOT_THEME,
    STATISTIC_SPECS,
    RuntimeMonitor,
    edge_refinement_candidate,
    edge_refinement_targets,
    _scan_energy_sampling,
    _ai_provider_redact,
    _broadband_refinement_level,
    _broadband_side,
    _cli_json_safe,
    _completed_pgm_map,
    _cooling_optics,
    _diagnostic_trace_config,
    _execution_psutil,
    _experiment_figure,
    _front_aperture,
    _front_aperture_controls,
    _full_scan_energy_grid,
    _full_scan_harmonics,
    _full_scan_tuning_ranges,
    _heat_acceptance,
    _heat_axes,
    _heat_cache_key,
    _heat_caption,
    _heat_configuration,
    _heat_controls,
    _heat_kind,
    _heat_mirror_surface,
    _heat_ml_bragg_track,
    _heat_ml_pair,
    _heat_setting_text,
    _heat_smooth_request,
    _heatmap_grid,
    _internal_cache_scope,
    _internal_point_count,
    _internal_scan_controls,
    _internal_worker_selection,
    _layout_detail_elements,
    _layout_element_scope,
    _misalignment_default_observation,
    _misalignment_launch,
    _misalignment_observations,
    _misalignment_opening,
    _misalignment_precise,
    _misalignment_prepare,
    _misalignment_radii,
    _misalignment_radius_preview,
    _misalignment_rml_values,
    _misalignment_surfaces,
    _mono_design_rml_optics,
    _optimizer_annotate,
    _optimizer_best,
    _optimizer_content_hash,
    _optimizer_point_key,
    _pgm_component_models,
    _point_scan_stages,
    _runtime_cleanup_messages,
    _steady_cooling_tasks,
    _survey_map_interpolated,
    _thermal_comparison_stages,
    _thermal_face_height,
    _traced_transmission_sections,
    _transient_optics,
    _workbench_finite,
    ai_proposed_config,
    analyze_beamline_evidence,
    build_ai_evidence,
    calculate_gap_tuning,
    gap_exit_flux_peak,
    gap_flux_obstruction,
    build_beamline_layout,
    build_sideview_figure,
    cff_grid,
    create_broadband_figure,
    create_heatload_figure,
    create_plot_figure,
    create_source_comparison_figure,
    create_source_figure,
    create_statistics_figure,
    export_heatload_csv,
    heatload_elements,
    heatload_operating_defaults,
    inspect_beamline,
    inspect_grating,
    load_heatload_result,
    load_source_result,
    make_energy_grid,
    parameter_activity,
    result_paths,
    run_ai_assistant,
    scan_absorption_edges,
    scan_preflight,
    source_kind,
    is_wave_source,
    validate_ai_proposals,
    validate_optimizer_request,
)

_AI_GUI_PROVIDERS={'Offline analysis':'offline','OpenAI':'openai','Local model (Ollama)':'ollama'}
_AI_OPTIMIZER_MODES={'Fixed energy':'fixed_energy','Energy and c':'energy_c'}


def _ai_gui_error(error):
    text=str(error)
    text=re.sub(r'(?i)Bearer\s+\S+','Bearer [redacted]',text)
    text=re.sub(r'\bsk-[A-Za-z0-9_-]{8,}','[redacted]',text)
    return text[:1500]


def _ai_gui_preferences(values):
    """A deliberately small preference schema: no prompts, context or secrets."""
    provider=str(values.get('provider','Offline analysis'))
    if provider not in _AI_GUI_PROVIDERS:raise ValueError('Choose a supported assistant provider.')
    model=str(values.get('model','')).strip()
    if model and (len(model)>160 or not re.fullmatch(r'[A-Za-z0-9_.:/-]+',model) or
            _ai_provider_redact(model,secrets=(os.environ.get('OPENAI_API_KEY','').strip(),))!=model):
        raise ValueError('Enter a model name of at most 160 characters, without credentials or a local file path.')
    endpoint=str(values.get('endpoint','http://127.0.0.1:11434')).strip().rstrip('/')
    try:
        url=_ai_urlsplit(endpoint)
        valid=(url.scheme=='http' and url.hostname in ('localhost','127.0.0.1','::1')
               and url.path in ('','/') and not url.username and not url.password
               and not url.query and not url.fragment and (url.port is None or 1<=url.port<=65535))
    except ValueError:valid=False
    if not valid:
        raise ValueError('The local model address must be a loopback HTTP base URL without credentials or a query.')
    return dict(provider=provider,model=model,endpoint=endpoint)


def _ai_gui_display(value,limit=130):
    if isinstance(value,(dict,list,tuple)):
        value=json.dumps(value,ensure_ascii=False,default=str)
    return str(value)[:limit]


def _ai_gui_finite(value):
    try:
        value=float(value)
        return value if math.isfinite(value) else None
    except (TypeError,ValueError,OverflowError):return None


def _ai_gui_verified_optimizer_best(report,current_config):
    """Recheck an imported recommendation against exact observations and policy."""
    best=report.get('best')
    if not isinstance(best,dict) or best.get('origin')!='exact RAY':
        raise ValueError('There is no exact RAY recommendation to apply.')
    original=report.get('config')
    if not isinstance(original,dict):
        raise ValueError('This report has no configuration provenance; inspect its values manually.')
    current=validate_config(current_config,require_files=False)
    original=validate_config(original,require_files=False)
    # Execution limits may be tuned without changing a finished scientific
    # result. Every source, optical and statistical control must still match.
    irrelevant={row['key'] for row in PARAMETER_SCHEMA if row['group']=='Execution'}
    irrelevant.update(('output_dir','startup_timeout_s','command_timeout_s','trace_timeout_s','quit_timeout_s'))
    if any(current.get(key)!=original.get(key) for key in current if key not in irrelevant):
        raise ValueError('The beamline, source, scan or statistical policy changed. Optimize the current settings before applying a point.')
    provenance=report.get('provenance') or {}
    expected=provenance.get('rml_sha256')
    if not expected or _optimizer_content_hash(current['rml_path'])!=expected:
        raise ValueError('The RML fingerprint is missing or its contents changed after optimization.')
    binary=(provenance.get('ray_binary') or {}).get('sha256')
    if not binary or _optimizer_content_hash(current['ray_executable'])!=binary:
        raise ValueError('The rayui-background fingerprint is missing or changed after optimization.')
    allowed={'mode','energy_ev','energies_ev','c_values','min_resolving_power','max_evaluations',
             'initial_points','batch_size','max_time_s','resume','exploration'}
    raw_options={key:value for key,value in (report.get('options') or {}).items() if key in allowed}
    if raw_options.get('mode','fixed_energy')=='fixed_energy':raw_options.pop('energies_ev',None)
    options=validate_optimizer_request(current,raw_options)
    candidates={_optimizer_point_key(energy,cff) for energy in options['energies_ev'] for cff in options['c_values']}
    rows=[]
    for row in report.get('observations') or []:
        if not isinstance(row,dict) or row.get('origin')!='exact RAY':continue
        energy=_ai_gui_finite(row.get('energy_eV'));cff=_ai_gui_finite(row.get('cff'))
        if energy is None or cff is None or _optimizer_point_key(energy,cff) not in candidates:continue
        rows.append(_optimizer_annotate(row,current,options))
    selected=_optimizer_best(rows)
    energy=_ai_gui_finite(best.get('energy_eV'));cff=_ai_gui_finite(best.get('cff'))
    if selected is None or energy is None or cff is None or not selected.get('feasible') or (
            _optimizer_point_key(selected['energy_eV'],selected['cff'])!=_optimizer_point_key(energy,cff)):
        raise ValueError('The recorded best point is not a qualified, feasible exact observation under the current policy.')
    return selected


class _WorkbenchAIMixin:
    """Opt-in language-model explanations; ML optimization stays exact-RAY based."""
    def _build_ai_tabs(self):
        self._ai_queue=queue.Queue()
        self._ai_token=0;self._ai_busy=False;self._ai_discarded=False;self._ai_closed=False
        self._ai_cancel_event=None;self._ai_answer=None;self._ai_packet=None
        self._ai_proposals=[];self._ai_answer_identity=None
        self._optimizer_data=None;self._optimizer_request_config=None;self._optimizer_finished=False
        self._optimizer_rows=[];self._optimizer_defaults_loaded=False
        outer=ttk.Frame(self.right_tabs,style='Card.TFrame')
        self.right_tabs.add(outer,text='AI tools');self.tabs['ai_tools']=outer
        self.ai_tools_notebook=ttk.Notebook(outer)
        self.ai_tools_notebook.pack(fill='both',expand=True,padx=7,pady=7)
        assistant=ttk.Frame(self.ai_tools_notebook,style='Card.TFrame')
        optimizer=ttk.Frame(self.ai_tools_notebook,style='Card.TFrame')
        self.ai_tools_notebook.add(assistant,text='AI Assistant')
        self.ai_tools_notebook.add(optimizer,text='Optimizer')
        self.ai_tools_notebook.bind('<<NotebookTabChanged>>',lambda event:self._optimizer_prefill_once())
        self._build_assistant_page(assistant)
        self._build_optimizer_page(optimizer)
        self._sync_ai_activity()

    def _ai_text_widget(self,parent,height=8):
        frame=ttk.Frame(parent,style='Card.TFrame');frame.pack(fill='both',expand=True)
        text=tk.Text(frame,wrap='word',height=height,relief='flat',padx=10,pady=8,
            background=paint.PANEL,foreground=paint.INK,font="TkDefaultFont")
        scroll=ttk.Scrollbar(frame,orient='vertical',command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');text.pack(fill='both',expand=True)
        return text

    @staticmethod
    def _ai_write_text(widget,text):
        widget.configure(state='normal');widget.delete('1.0','end')
        widget.insert('1.0',str(text));widget.configure(state='disabled')

    def _build_assistant_page(self,parent):
        header=ttk.Frame(parent,style='Card.TFrame',padding=(10,8));header.pack(fill='x')
        ttk.Label(header,text='Choose and preview the evidence, then analyze your question.',
                  style='Section.TLabel').pack(anchor='w')
        provider_row=ttk.Frame(header,style='Card.TFrame');provider_row.pack(fill='x',pady=(7,0))
        self.ai_provider=tk.StringVar(value='Offline analysis');self.ai_model=tk.StringVar(value='')
        self.ai_endpoint=tk.StringVar(value='http://127.0.0.1:11434')
        self.ai_status=tk.StringVar(value='Offline numerical analysis is ready. No model or network connection is used in this mode.')
        self.ai_key_status=tk.StringVar(value='')
        caption=ttk.Label(provider_row,text='Provider',style='Card.TLabel')
        caption.pack(side='left',padx=(0,7))
        self.ai_provider_editor=ttk.Combobox(provider_row,textvariable=self.ai_provider,
            values=tuple(_AI_GUI_PROVIDERS),state='readonly',width=24)
        self.ai_provider_editor.pack(side='left')
        _parameter_help(self.ai_provider_editor, 'Choose offline analysis, a local language model or OpenAI. Preview evidence shows what the selected provider can receive.', caption)
        self.ai_provider_editor.bind('<<ComboboxSelected>>',lambda event:self._sync_ai_activity())
        ttk.Button(provider_row,text='Save preferences',command=self._save_ai_preferences).pack(side='right')
        self.ai_ask_button=ttk.Button(provider_row,text='Ask / analyze',command=self._ask_ai,style='Run.TButton')
        self.ai_ask_button.pack(side='right',padx=5)
        self.ai_cancel_button=ttk.Button(provider_row,text='Cancel answer',command=self._cancel_ai_request,state='disabled')
        self.ai_cancel_button.pack(side='right')
        self.ai_scope_vars={key:tk.BooleanVar(value=default) for key,default in
            (('rml',True),('results',True),('trace',True),('logs',False))}
        scope=ttk.Frame(parent,style='Card.TFrame',padding=(10,0,10,4));scope.pack(fill='x')
        ttk.Label(scope,text='Selected evidence',style='Muted.TLabel').pack(side='left',padx=(0,7))
        self._ai_scope_editors=[]
        for key,label in (('rml','RML'),('results','Results'),('trace','Ray snapshot'),('logs','Run log')):
            editor=ttk.Checkbutton(scope,text=label,variable=self.ai_scope_vars[key]);editor.pack(side='left',padx=(0,7))
            _WorkbenchTooltip(editor,f'Include {label} in the evidence packet. Preview evidence shows the exact contents.')
            self._ai_scope_editors.append(editor)
        self.ai_preview_button=ttk.Button(scope,text='Preview evidence',command=self._preview_ai_evidence)
        self.ai_preview_button.pack(side='right')
        status=ttk.Label(parent,textvariable=self.ai_status,style='Muted.TLabel',wraplength=850,
                         padding=(10,3,10,7),justify='left');status.pack(fill='x')
        status.bind('<Configure>',lambda event:status.configure(wraplength=max(180,event.width-20)))
        self.ai_pages=ttk.Notebook(parent);self.ai_pages.pack(fill='both',expand=True,padx=7,pady=(0,7))
        frames={}
        for name in ('Question & answer','Evidence','Proposed settings','Connection'):
            frame=ttk.Frame(self.ai_pages,style='Card.TFrame');self.ai_pages.add(frame,text=name);frames[name]=frame
        self._ai_evidence_tab=frames['Evidence'];self._ai_proposal_tab=frames['Proposed settings']
        question=frames['Question & answer']
        quick=ttk.Frame(question,style='Card.TFrame',padding=5);quick.pack(fill='x')
        prompts=(('Results','Analyze the exact results and identify useful flux and resolving-power compromises.'),
                 ('Optic losses','Identify the largest optical losses using only verified exported-ray evidence.'),
                 ('Run diagnosis','Explain worker allocation, ray statistics and runtime warnings from the selected evidence.'),
                 ('Plan scan','Plan a survey scan from 500 to 1000 eV, c = 1.5, 2, 3, with 3% flux uncertainty.'))
        for label,prompt in prompts:
            ttk.Button(quick,text=label,command=lambda value=prompt:self._ai_set_question(value)).pack(side='left',padx=2)
        self.ai_question=tk.Text(question,height=3,wrap='word',font=(self.font,10),relief='solid',borderwidth=1,
            background=paint.PANEL,foreground=paint.INK,padx=8,pady=6)
        self.ai_question.pack(fill='x',padx=7,pady=(0,5))
        self.ai_question.insert('1.0','Analyze the current beamline results and explain the evidence for your recommendations.')
        self.ai_answer_text=self._ai_text_widget(question)
        self._ai_write_text(self.ai_answer_text,'Choose evidence and ask a question. Offline analysis works without an API key.\n\n'
            'OpenAI and local language models are optional. They are called only when you select that provider and choose Ask / analyze.')
        self.ai_evidence_text=self._ai_text_widget(frames['Evidence'])
        self._ai_write_text(self.ai_evidence_text,'Preview evidence shows the exact bounded packet used for an answer. Paths, secrets and raw ray tables are excluded.')
        self._build_ai_proposals(frames['Proposed settings'])
        self._build_ai_connection(frames['Connection'])
        self._load_ai_preferences()

    def _build_ai_connection(self,parent):
        form=ttk.Frame(parent,style='Card.TFrame',padding=14);form.pack(fill='both',expand=True)
        form.columnconfigure(1,weight=1)
        captions = []
        for row,label in enumerate(('Model name','Local server')):
            caption = ttk.Label(form,text=label,style='Card.TLabel')
            caption.grid(row=row,column=0,sticky='w',padx=(0,10),pady=7)
            captions.append(caption)
        self.ai_model_editor=ttk.Entry(form,textvariable=self.ai_model)
        self.ai_model_editor.grid(row=0,column=1,sticky='ew',pady=7)
        self.ai_endpoint_editor=ttk.Entry(form,textvariable=self.ai_endpoint)
        self.ai_endpoint_editor.grid(row=1,column=1,sticky='ew',pady=7)
        _parameter_help(self.ai_model_editor,'Model name available through the selected provider.',captions[0])
        _parameter_help(self.ai_endpoint_editor,'Loopback address of the local Ollama server.',captions[1])
        ttk.Label(form,textvariable=self.ai_key_status,style='Muted.TLabel',wraplength=650,
                  justify='left').grid(row=2,column=0,columnspan=2,sticky='w',pady=(10,8))
        ttk.Label(form,text='OpenAI reads OPENAI_API_KEY from the environment. No key is stored in scan settings, '
            'preferences, reports or the source file. Enter the API model name available to your account.\n\n'
            'Local model mode connects only to a loopback Ollama server. Start the server and install a model separately, '
            'then enter its model name. Local inference shares your computer’s resources with RAY.\n\n'
            'Only the checked evidence packet and this question are sent when you ask. The Evidence page shows the packet. '
            'No persistent conversation, raw XML or full raw-ray table is sent.',
            style='Muted.TLabel',wraplength=650,justify='left').grid(row=3,column=0,columnspan=2,sticky='nw',pady=8)

    def _build_ai_proposals(self,parent):
        top=ttk.Frame(parent,style='Card.TFrame',padding=8);top.pack(fill='x')
        ttk.Label(top,text='Review every change. Apply settings never starts a scan.',style='Muted.TLabel').pack(side='left')
        self.ai_apply_button=ttk.Button(top,text='Apply settings',command=self._apply_ai_settings,state='disabled')
        self.ai_apply_button.pack(side='right')
        ttk.Button(top,text='Export analysis…',command=self._export_ai_analysis).pack(side='right',padx=5)
        columns=('parameter','old','new','reason')
        self.ai_proposal_tree=ttk.Treeview(parent,columns=columns,show='headings',height=8)
        for name,width in zip(columns,(150,110,110,320)):
            self.ai_proposal_tree.heading(name,text={'parameter':'Parameter','old':'Current','new':'Proposed','reason':'Reason'}[name])
            self.ai_proposal_tree.column(name,width=width,minwidth=65,stretch=True)
        bar=ttk.Scrollbar(parent,orient='vertical',command=self.ai_proposal_tree.yview)
        self.ai_proposal_tree.configure(yscrollcommand=bar.set)
        bar.pack(side='right',fill='y');self.ai_proposal_tree.pack(fill='both',expand=True,padx=(7,0),pady=(0,7))

    def _ai_preferences_path(self):
        return Path(self._settings_file).with_name('beamline_ai_preferences.json')

    def _load_ai_preferences(self):
        try:
            path=self._ai_preferences_path()
            if not path.is_file():return
            values=_ai_gui_preferences(json.loads(path.read_text(encoding='utf-8')))
            self.ai_provider.set(values['provider']);self.ai_model.set(values['model']);self.ai_endpoint.set(values['endpoint'])
        except (OSError,ValueError,TypeError):
            self.ai_status.set('Saved AI preferences could not be loaded; offline defaults are active.')

    def _save_ai_preferences(self):
        try:
            values=_ai_gui_preferences(dict(provider=self.ai_provider.get(),model=self.ai_model.get(),endpoint=self.ai_endpoint.get()))
            path=self._ai_preferences_path();path.parent.mkdir(parents=True,exist_ok=True)
            _atomic_json(path,values)
            self.ai_status.set('Provider, model and local server preferences saved. No question, evidence or key was saved.')
        except Exception as error:messagebox.showerror('AI preferences',_ai_gui_error(error),parent=self.root)

    def _ai_set_question(self,value):
        self.ai_question.delete('1.0','end');self.ai_question.insert('1.0',value)

    def _ai_data_identity(self):
        """New documents/runs invalidate replies; progress within one run does not."""
        selected={key:bool(value.get()) for key,value in self.ai_scope_vars.items()}
        document=self._scan_rml_document() if selected.get('rml') else None
        raw=self._raw_config()
        result=getattr(self,'result',None) if selected.get('results') else None
        metadata=(result or {}).get('metadata') or {}
        result_identity=((metadata.get('config'),(metadata.get('beamline') or {}).get('rml_sha256'),
                         getattr(self,'_preview_generation',None)) if selected.get('results') else None)
        if result is not None and not metadata:result_identity=(id(result),)
        return json.dumps(_cli_json_safe(dict(selection=selected,config=raw,
            rml_sha=(document or {}).get('rml_sha256'),result=result_identity,
            trace=id(getattr(self,'_sideview_trace_data',None)) if selected.get('trace') else None)),
            sort_keys=True,ensure_ascii=False,default=str)

    def _capture_ai_evidence(self,question=''):
        selected={key:bool(value.get()) for key,value in self.ai_scope_vars.items()}
        if not any(selected.values()):raise ValueError('Select at least one evidence source.')
        raw=self._raw_config()
        try:config=validate_config(raw,require_files=False)
        except (TypeError,ValueError):config=raw
        log_text=''
        if selected['logs'] and hasattr(self,'log'):
            log_text=self.log.get('end-300l','end-1c')
        return build_ai_evidence(config=config,result=getattr(self,'result',None),
            rml_document=self._scan_rml_document(),traced_data=getattr(self,'_sideview_trace_data',None),
            log_text=log_text,runtime=getattr(self,'_execution_snapshot',None),
            include_rml=selected['rml'],include_results=selected['results'],
            include_logs=selected['logs'],include_trace=selected['trace'],question=question)

    def _preview_ai_evidence(self):
        if self._ai_busy:return
        try:
            packet=self._capture_ai_evidence(self.ai_question.get('1.0','end-1c').strip())
            self._ai_write_text(self.ai_evidence_text,json.dumps(_cli_json_safe(packet),indent=2,ensure_ascii=False))
            self.ai_pages.select(self._ai_evidence_tab)
            self.ai_status.set('Evidence preview only. No model request or raytracing has started.')
        except Exception as error:messagebox.showerror('Evidence preview',_ai_gui_error(error),parent=self.root)

    def _ask_ai(self):
        if self._ai_busy:return
        try:
            question=self.ai_question.get('1.0','end-1c').strip()
            if not question:raise ValueError('Enter a question or choose a quick action.')
            prefs=_ai_gui_preferences(dict(provider=self.ai_provider.get(),model=self.ai_model.get(),endpoint=self.ai_endpoint.get()))
            provider=_AI_GUI_PROVIDERS[prefs['provider']]
            if provider!='offline' and not prefs['model']:raise ValueError('Enter a model name on the Connection page first.')
            packet=self._capture_ai_evidence(question)
            identity=self._ai_data_identity()
            self._ai_token+=1;token=self._ai_token
            self._ai_busy=True;self._ai_discarded=False;self._ai_cancel_event=threading.Event()
            self._ai_packet=packet;self._ai_answer=None;self._ai_proposals=[]
            self._ai_answer_identity=None
            self._ai_request_identity=identity
            self._ai_request_caption=f'{_ai_datetime.now().astimezone().strftime("%H:%M:%S")} · {prefs["provider"]}'
            self._ai_write_text(self.ai_evidence_text,json.dumps(_cli_json_safe(packet),indent=2,ensure_ascii=False))
            self._ai_refresh_proposals()
            self.ai_status.set('Analyzing a captured snapshot locally…' if provider=='offline' else
                f'Requesting {prefs["provider"]} · {prefs["model"]} · selected evidence only…')
            self._sync_ai_activity()
            cancel=self._ai_cancel_event;output=self._ai_queue
            def work():
                try:
                    answer=(analyze_beamline_evidence(packet,question) if provider=='offline' else
                        run_ai_assistant(provider,packet,question=question,model=prefs['model'],
                            endpoint=prefs['endpoint'],cancel_event=cancel,timeout_s=45))
                    output.put(('answer',dict(token=token,identity=identity,answer=answer)))
                except Exception as error:output.put(('answer_error',dict(token=token,message=_ai_gui_error(error))))
            threading.Thread(target=work,name='beamline-ai-answer',daemon=True).start()
        except Exception as error:
            self.ai_status.set('Could not analyze: '+_ai_gui_error(error))
            messagebox.showerror('AI Assistant',_ai_gui_error(error),parent=self.root)

    def _cancel_ai_request(self):
        if not getattr(self,'_ai_busy',False):return
        self._ai_discarded=True
        if self._ai_cancel_event is not None:self._ai_cancel_event.set()
        self.ai_status.set('Answer discarded. Waiting for the current request to end; network inference may continue until timeout.')
        self._sync_ai_activity()

    def _ai_accept_answer(self,payload):
        if payload.get('token')!=self._ai_token:return
        self._ai_busy=False
        if self._ai_discarded or self._ai_closed:
            self.ai_status.set('Answer cancelled. No late response was applied.')
            self._sync_ai_activity();return
        try:current=self._ai_data_identity()
        except Exception:current=None
        if current!=payload.get('identity'):
            self.ai_status.set('The selected document or run changed while answering. Ask again for the new scope.')
            self._sync_ai_activity();return
        answer=payload['answer']
        if not isinstance(answer,dict):raise ValueError('The assistant returned an invalid answer.')
        ids=[item['id'] for item in (self._ai_packet or {}).get('evidence',[]) if isinstance(item,dict) and 'id' in item]
        proposals=[]
        if answer.get('proposed_settings'):
            try:
                config=validate_config(self._raw_config(),require_files=False)
                proposals=validate_ai_proposals(answer['proposed_settings'],config,evidence_ids=ids)
            except (TypeError,ValueError) as error:
                # Partly edited inputs must not hide a useful diagnosis. Only
                # validated proposals can reach the Apply action.
                answer=dict(answer,warnings=list(answer.get('warnings') or [])+[
                    'Settings were not made applicable: '+_ai_gui_error(error)])
        self._ai_answer=answer;self._ai_proposals=proposals;self._ai_answer_identity=current
        parts=[str(answer.get('summary',''))]
        for title,key in (('Findings','findings'),('Recommendations','recommendations')):
            values=answer.get(key,[])
            if values:parts.append('\n'+title)
            for item in values:
                if not isinstance(item,dict):continue
                parts.append(str(item.get('title',''))+'\n'+str(item.get('detail','')))
                refs=item.get('evidence_ids') or []
                if refs:parts.append('Evidence: '+', '.join(map(str,refs)))
        if answer.get('warnings'):parts.append('\nNotes\n'+'\n'.join(map(str,answer['warnings'])))
        self._ai_write_text(self.ai_answer_text,'\n\n'.join(parts))
        engine='Offline numerical analysis' if answer.get('engine')=='offline-analysis' else 'Language-model explanation'
        self.ai_status.set(f'{engine} · captured {self._ai_request_caption}. '
            'The answer refers to this saved evidence snapshot; a live scan may have advanced.')
        self._ai_refresh_proposals();self._sync_ai_activity()

    def _ai_refresh_proposals(self):
        tree=getattr(self,'ai_proposal_tree',None)
        if tree is not None:
            tree.delete(*tree.get_children())
            for index,item in enumerate(self._ai_proposals):
                label=_CONFIG_LABELS.get(item['key'],item['key'])
                tree.insert('', 'end',iid=str(index),values=(label,_ai_gui_display(item.get('old')),
                    _ai_gui_display(item.get('new')),_ai_gui_display(item.get('reason',''),230)))

    def _apply_ai_settings(self):
        if self.busy or self._ai_busy or not self._ai_proposals:return
        try:
            if self._ai_answer_identity!=self._ai_data_identity():
                raise ValueError('Settings or data changed after the answer. Ask again before applying this proposal.')
            config=ai_proposed_config(self._ai_proposals,validate_config(self._raw_config(),require_files=False))
            self._set_config(config);self._sync_activity();self._load_rml(show_error=False)
            self._persist_settings(config)
            self.dirty_caption.set('Assistant settings applied · review the inputs in Energy curves before starting the scan.')
            self.ai_status.set('Validated settings applied. No scan or RML write was started.')
            self._ai_proposals=[];self._ai_refresh_proposals();self._sync_ai_activity()
        except Exception as error:messagebox.showerror('Apply assistant settings',_ai_gui_error(error),parent=self.root)

    def _export_ai_analysis(self):
        if not self._ai_answer:
            messagebox.showinfo('Export analysis','Ask a question first.',parent=self.root);return
        path=ask_save_file(parent=self.root,title='Export evidence-based analysis',
            defaultextension='.json',initialfile='beamline_ai_analysis.json',filetypes=[('JSON','*.json')])
        if path:_atomic_json(Path(path),_cli_json_safe(dict(schema=1,application=SCRIPT_VERSION,
            captured=self._ai_request_caption,evidence=self._ai_packet,answer=self._ai_answer)))

    def _build_optimizer_page(self,parent):
        hints = {
            'mode': 'Search at a fixed energy or across a set of energies and c factors.',
            'energy_ev': 'Photon energy in eV for a fixed-energy search.',
            'c_values': 'Candidate PGM c factors. Leave blank to use the scan grid.',
            'energies_ev': 'Candidate energies in eV for a two-dimensional search. Leave blank to use the scan grid.',
            'min_resolving_power': 'Minimum E/ΔE required for a point to qualify.',
            'max_evaluations': 'Maximum number of exact evaluations allowed in the search.',
            'max_time_s': 'Time budget in seconds before the optimizer requests cancellation. RAY cleanup can take longer.',
            'batch_size': 'Number of candidate points selected together for evaluation.',
        }
        controls=ttk.Frame(parent,style='Card.TFrame',padding=10);controls.pack(fill='x')
        ttk.Label(controls,text='Learn from exact RAY evaluations and search for high flux under a resolving-power constraint.',
                  style='Section.TLabel',wraplength=800).grid(row=0,column=0,columnspan=4,sticky='w',pady=(0,8))
        self.optimizer_vars={key:tk.StringVar(value=value) for key,value in
            (('mode','Fixed energy'),('energy_ev','500'),('c_values',''),('energies_ev',''),
             ('min_resolving_power','10000'),('max_evaluations','12'),('max_time_s','600'),('batch_size','2'))}
        self.optimizer_resume=tk.BooleanVar(value=True)
        self.optimizer_status=tk.StringVar(value='No optimization has run. Predictions guide sampling; recommendations require exact RAY results.')
        self._optimizer_editors={}
        specs=(('Search','mode'),('Energy [eV]','energy_ev'),('c candidates','c_values'),('Energy candidates [eV]','energies_ev'),
               ('Minimum E/ΔE','min_resolving_power'),('Evaluation budget','max_evaluations'),('Time budget [s]','max_time_s'),('Batch size','batch_size'))
        for index,(label,key) in enumerate(specs):
            row=1+index//2;column=(index%2)*2
            caption=ttk.Label(controls,text=label,style='Card.TLabel')
            caption.grid(row=row,column=column,sticky='w',padx=(0,7),pady=3)
            if key=='mode':
                editor=ttk.Combobox(controls,textvariable=self.optimizer_vars[key],values=tuple(_AI_OPTIMIZER_MODES),state='readonly',width=18)
                editor.bind('<<ComboboxSelected>>',lambda event:self._sync_ai_activity())
            else:editor=ttk.Entry(controls,textvariable=self.optimizer_vars[key],width=20)
            editor.grid(row=row,column=column+1,sticky='ew',padx=(0,14),pady=3)
            self._optimizer_editors[key]=editor
            _parameter_help(editor, hints[key], caption)
        controls.columnconfigure(1,weight=1);controls.columnconfigure(3,weight=1)
        self.optimizer_resume_editor=ttk.Checkbutton(controls,text='Resume compatible exact evaluations',
            variable=self.optimizer_resume)
        _WorkbenchTooltip(self.optimizer_resume_editor,'Reuse compatible exact evaluations from an earlier optimization.')
        self.optimizer_resume_editor.grid(row=5,column=0,columnspan=4,sticky='w',pady=(5,0))
        ttk.Label(controls,text='Blank candidate fields use the Scan grid. The time limit requests cancellation; RAY cleanup may take longer.',
            style='Muted.TLabel',wraplength=800).grid(row=6,column=0,columnspan=4,sticky='w',pady=(4,0))
        actions=ttk.Frame(parent,style='Card.TFrame',padding=(10,0,10,5));actions.pack(fill='x')
        self.optimizer_run_button=ttk.Button(actions,text='Run optimizer',command=self._start_optimizer,style='Run.TButton')
        self.optimizer_run_button.pack(side='left')
        self.optimizer_stop_button=ttk.Button(actions,text='Stop',command=self.cancel_calculation,state='disabled',style='Stop.TButton')
        self.optimizer_stop_button.pack(side='left',padx=5)
        self.optimizer_grid_button=ttk.Button(actions,text='Use scan grid',command=self._optimizer_use_scan_grid)
        self.optimizer_grid_button.pack(side='left')
        self.optimizer_open_button=ttk.Button(actions,text='Open report…',command=self._open_optimizer_report)
        self.optimizer_open_button.pack(side='right')
        self.optimizer_apply_button=ttk.Button(actions,text='Apply best point',command=self._apply_optimizer_best,state='disabled')
        self.optimizer_apply_button.pack(side='right',padx=5)
        status=ttk.Label(parent,textvariable=self.optimizer_status,style='Muted.TLabel',wraplength=850,padding=(10,3,10,7));status.pack(fill='x')
        status.bind('<Configure>',lambda event:status.configure(wraplength=max(180,event.width-20)))
        pages=ttk.Notebook(parent);pages.pack(fill='both',expand=True,padx=7,pady=(0,7))
        table=ttk.Frame(pages);plot=ttk.Frame(pages);details=ttk.Frame(pages)
        pages.add(table,text='Exact evaluations');pages.add(plot,text='Flux / resolving power');pages.add(details,text='Run details')
        columns=('energy','c','flux','resolution','quality','status')
        self.optimizer_tree=ttk.Treeview(table,columns=columns,show='headings',height=8)
        for key,label,width in zip(columns,('Energy [eV]','c','Sample flux [ph/s]','E/ΔE','Qualified','Status'),(100,65,155,105,80,140)):
            self.optimizer_tree.heading(key,text=label);self.optimizer_tree.column(key,width=width,minwidth=55,stretch=True)
        scroll=ttk.Scrollbar(table,orient='vertical',command=self.optimizer_tree.yview)
        self.optimizer_tree.configure(yscrollcommand=scroll.set);scroll.pack(side='right',fill='y');self.optimizer_tree.pack(fill='both',expand=True)
        self.optimizer_plot_panel=_WorkbenchPlotPanel(plot)
        self.optimizer_details_text=self._ai_text_widget(details)
        self._ai_write_text(self.optimizer_details_text,'The saved optimization report includes exact evaluations, model history, budgets and provenance.')

    def _optimizer_prefill_once(self):
        if getattr(self,'_optimizer_defaults_loaded',True):return
        self._optimizer_use_scan_grid()

    def _optimizer_use_scan_grid(self):
        if self.busy:return
        try:
            config=validate_config(self._raw_config(),require_files=False)
            self.optimizer_vars['energy_ev'].set(f'{config["energy_min_ev"]:g}')
            self.optimizer_vars['c_values'].set(', '.join(f'{value:g}' for value in config['c_values']))
            self.optimizer_vars['energies_ev'].set('')
            self._optimizer_defaults_loaded=True
        except Exception:
            self.optimizer_status.set('Complete the Scan setup values before importing the grid.')

    def _optimizer_options(self,config):
        raw={key:variable.get().strip() for key,variable in self.optimizer_vars.items()}
        raw['mode']=_AI_OPTIMIZER_MODES.get(raw['mode'],raw['mode'])
        options=dict(mode=raw['mode'],energy_ev=float(raw['energy_ev']),
            c_values=_as_sequence(raw['c_values'],float) if raw['c_values'] else config['c_values'],
            min_resolving_power=float(raw['min_resolving_power']),max_evaluations=int(raw['max_evaluations']),
            initial_points=3,batch_size=int(raw['batch_size']),max_time_s=float(raw['max_time_s']),
            resume=bool(self.optimizer_resume.get()))
        if raw['mode']=='energy_c' and raw['energies_ev']:
            options['energies_ev']=_as_sequence(raw['energies_ev'],float)
        return validate_optimizer_request(config,options)

    def _start_optimizer(self):
        if self.busy:return
        try:
            if not self._resolve_rml_selection():return
            config=validate_config(self._raw_config(),require_files=True)
            options=self._optimizer_options(config)
            directory=Path(config['output_dir']).expanduser().resolve()/('optimizer_'+_ai_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            directory.mkdir(parents=True,exist_ok=False)
            output=directory/'optimizer_result.json';cancel=directory/'cancel.requested';request=directory/'request.json'
            request.write_text(json.dumps(dict(config=config,options=options,cancel_file=str(cancel)),indent=2),encoding='utf-8')
            kwargs=dict(stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
            if os.name=='nt':kwargs['creationflags']=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
            else:kwargs['start_new_session']=True
            process=subprocess.Popen(workbench_command(WORKBENCH_ENTRY,'--optimizer',str(request),str(output)),
                                     env=worker_environment(),**kwargs)
            self.process=process;self._worker_kind='optimizer';self.cancel_file=cancel
            self.busy=True;self.cancel_requested=False;self._cancel_at=None;self.started=time.monotonic()
            self._last_activity=self._stage_started=self.started;self._stage_name='Exact RAY optimization'
            self._optimizer_request_config=config;self._optimizer_output=output;self._optimizer_finished=False
            self._optimizer_rows=[];self._optimizer_data=None;self._optimizer_refresh_rows()
            self._reset_execution_status()
            self._monitor.set_worker_pid(process.pid,ray_executable=config['ray_executable'])
            self.progress['value']=0;self.remaining.set('Remaining  —')
            self.optimizer_status.set('Optimizer started. Only completed exact RAY points can qualify as a recommendation.')
            self.status.set('Optimizing exact RAY operating points…');self._sync_activity()
            output_queue=self._ai_queue
            def read():
                try:
                    for line in process.stdout:
                        for segment in line.rstrip('\r\n').split('\r'):
                            if self.EVENT_PREFIX in segment:
                                try:event=json.loads(segment.split(self.EVENT_PREFIX,1)[1])
                                except json.JSONDecodeError:output_queue.put(('optimizer_log',segment))
                                else:output_queue.put(('optimizer_event',event))
                            elif segment:output_queue.put(('optimizer_log',segment))
                finally:output_queue.put(('optimizer_exit',process.wait()))
            threading.Thread(target=read,name='beamline-optimizer-output',daemon=True).start()
        except Exception as error:messagebox.showerror('Run optimizer',_ai_gui_error(error),parent=self.root)

    def _optimizer_refresh_rows(self):
        tree=getattr(self,'optimizer_tree',None)
        if tree is not None:
            tree.delete(*tree.get_children())
            def number(value):
                value=_ai_gui_finite(value)
                return '—' if value is None else f'{value:.6g}'
            for index,row in enumerate(self._optimizer_rows):
                tree.insert('','end',iid=str(index),values=(number(row.get('energy_eV')),number(row.get('cff')),
                    number(row.get('beamline_flux')),number(row.get('resolving_power')),
                    'Yes' if row.get('qualified') and row.get('feasible') else 'No',str(row.get('status','exact RAY'))))
        if getattr(self,'optimizer_plot_panel',None) is not None:self._optimizer_render_plot()

    def _optimizer_render_plot(self):
        # Tk resizes the canvas after embedding. Keep the layout engine active
        # so labels are measured again at the actual, sometimes shallow height.
        figure=Figure(figsize=(7.5,3.7),dpi=100,layout='constrained');figure.set_facecolor(paint.PANEL)
        figure.get_layout_engine().set(w_pad=.035,h_pad=.025)
        axis=figure.add_subplot(111)
        rows=[row for row in self._optimizer_rows if _ai_gui_finite(row.get('beamline_flux')) is not None
              and _ai_gui_finite(row.get('resolving_power')) is not None]
        for qualified,color,label in ((False,paint.RED,'Exact RAY · not qualified'),(True,paint.CYAN,'Exact RAY · qualified')):
            group=[r for r in rows if bool(r.get('qualified') and r.get('feasible'))==qualified]
            if group:axis.scatter([r['resolving_power'] for r in group],[r['beamline_flux'] for r in group],
                color=color,s=35,label=label,edgecolors='white',linewidths=.5)
        axis.set_xlabel('Resolving power E/ΔE',fontsize=8,labelpad=3)
        axis.set_ylabel('Sample flux [ph/s]',fontsize=8,labelpad=3)
        axis.set_title('Measured trade-off · exact RAY points only',fontsize=9,color=paint.INK,pad=4)
        axis.tick_params(labelsize=8);axis.grid(True,color=paint.GRID,alpha=.8)
        axis.xaxis.get_offset_text().set_fontsize(7)
        axis.yaxis.get_offset_text().set_fontsize(7)
        if rows:axis.legend(fontsize=7)
        self.optimizer_plot_panel.replace(figure)

    def _handle_optimizer_event(self,event):
        self._last_activity=time.monotonic()
        kind=event.get('type','message');message=event.get('message') or event.get('stage')
        if kind in ('execution_status','ray_budget','worker_status','heartbeat'):
            # These carry owned-process telemetry only. A batch's result or
            # finished event must never replace the main performance result.
            self._handle_event(event)
            return
        if kind=='optimizer_finished':
            if not self.cancel_requested:self._accept_optimizer_report(event.get('result_path') or self._optimizer_output)
        elif kind=='optimizer_progress':
            row=event.get('point')
            if isinstance(row,dict):
                identity=(row.get('energy_eV'),row.get('cff'))
                self._optimizer_rows=[r for r in self._optimizer_rows if (r.get('energy_eV'),r.get('cff'))!=identity]+[row]
                self._optimizer_refresh_rows()
            if event.get('percent') is not None:self.progress['value']=float(event['percent'])
            self.optimizer_status.set(str(message or f'{event.get("completed",0)} exact evaluations completed.'))
        elif kind=='stage':
            self._stage_name=str(event.get('stage') or message);self._stage_started=self._last_activity
        elif kind=='error':
            self.optimizer_status.set('Optimizer failed: '+_ai_gui_error(message or 'See Run log'))
        elif kind=='cancelled':self.optimizer_status.set('Optimizer cancelled. Completed exact evaluations remain checkpointed.')
        if message:self._event_log('Optimizer · '+_ai_gui_error(message))

    def _finish_optimizer(self,code):
        if code==0 and not self.cancel_requested and not self._optimizer_finished:
            try:self._accept_optimizer_report(self._optimizer_output)
            except Exception as error:self.optimizer_status.set('Could not open optimizer result: '+_ai_gui_error(error))
        self.busy=False;self.process=None;self._monitor.set_worker_pid(None);self.remaining.set('Remaining  —')
        self._execution_outcome=('cancelled' if self.cancel_requested else
                                 'completed' if code==0 and self._optimizer_finished else 'failed')
        self._finish_execution_status()
        if self.cancel_requested:
            self.optimizer_status.set('Optimizer cancelled. Completed exact evaluations remain checkpointed.')
            self.status.set('Optimizer cancelled')
        elif not self._optimizer_finished:self.status.set('Optimizer failed · see Run log')
        self.activity.set('Optimizer stopped · no active optimizer worker')
        self._worker_kind='scan';self._sync_activity()

    def _open_optimizer_report(self):
        if self.busy:return
        path=ask_open_file(parent=self.root,title='Open optimizer report',filetypes=[('Optimizer report','*.json')])
        if path:
            try:self._accept_optimizer_report(path)
            except Exception as error:messagebox.showerror('Open optimizer report',_ai_gui_error(error),parent=self.root)

    def _accept_optimizer_report(self,path):
        path=Path(path)
        if path.stat().st_size>16*1024*1024:raise ValueError('Optimizer report is too large.')
        data=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data,dict) or type(data.get('schema')) is not int or data['schema']!=1 or not isinstance(data.get('observations'),list):
            raise ValueError('This file is not an optimizer report.')
        if len(data['observations'])>20000:raise ValueError('Optimizer report has too many observations.')
        if any(not isinstance(row,dict) for row in data['observations']):
            raise ValueError('Optimizer observations must be objects.')
        self._optimizer_data=data;self._optimizer_rows=data['observations'];self._optimizer_finished=True
        if isinstance(data.get('config'),dict):self._optimizer_request_config=data['config']
        self._optimizer_refresh_rows()
        best=data.get('best')
        detail=f"{len(self._optimizer_rows)} exact points · {data.get('status','completed')}"
        if isinstance(best,dict) and all(_ai_gui_finite(best.get(key)) is not None for key in ('energy_eV','cff','beamline_flux')):
            detail+=f" · reported best E={float(best['energy_eV']):g} eV, c={float(best['cff']):g}, flux={float(best['beamline_flux']):.4g} ph/s"
        else:detail+=' · no qualified feasible point found'
        self.optimizer_status.set(detail)
        self._ai_write_text(self.optimizer_details_text,json.dumps(_cli_json_safe(data),indent=2,ensure_ascii=False))
        self.status.set('Optimizer report opened');self.progress['value']=100;self._sync_ai_activity()

    def _apply_optimizer_best(self):
        if self.busy:return
        try:
            current=validate_config(self._raw_config(),require_files=False)
            best=_ai_gui_verified_optimizer_best(self._optimizer_data or {},current)
            energy=float(best['energy_eV']);cff=float(best['cff'])
            proposals=[dict(key='energy_min_ev',new=energy),dict(key='energy_max_ev',new=energy),dict(key='c_values',new=[cff])]
            config=ai_proposed_config(proposals,current)
            self._set_config(config);self._sync_activity();self._load_rml(show_error=False);self._persist_settings(config)
            self.dirty_caption.set('Exact optimizer point applied · review the inputs in Energy curves before starting the scan.')
            self.optimizer_status.set(f'Applied E={energy:g} eV and c={cff:g}. No scan was started.')
        except Exception as error:messagebox.showerror('Apply optimizer point',_ai_gui_error(error),parent=self.root)

    def _poll_ai_jobs(self):
        output=getattr(self,'_ai_queue',None)
        if output is None:return
        for _ in range(150):
            try:kind,payload=output.get_nowait()
            except queue.Empty:break
            try:
                if kind=='answer':self._ai_accept_answer(payload)
                elif kind=='answer_error':
                    if payload.get('token')==self._ai_token:
                        self._ai_busy=False
                        self.ai_status.set('Answer cancelled.' if self._ai_discarded else 'Assistant error: '+payload['message'])
                        self._sync_ai_activity()
                elif kind=='optimizer_event':self._handle_optimizer_event(payload)
                elif kind=='optimizer_log':self._append_log(payload)
                elif kind=='optimizer_exit':self._finish_optimizer(payload)
            except Exception as error:
                if kind in ('answer','answer_error'):self._ai_busy=False
                self.ai_status.set('AI tools update: '+_ai_gui_error(error))
                self._event_log('AI tools update: '+_ai_gui_error(error));self._sync_ai_activity()

    def _sync_ai_activity(self):
        if not hasattr(self,'ai_provider'):return
        active=bool(getattr(self,'_ai_busy',False));busy=bool(getattr(self,'busy',False))
        provider=_AI_GUI_PROVIDERS.get(self.ai_provider.get(),'offline')
        self.ai_provider_editor.configure(state='disabled' if active else 'readonly')
        self.ai_model_editor.configure(state='normal' if not active and provider!='offline' else 'disabled')
        self.ai_endpoint_editor.configure(state='normal' if not active and provider=='ollama' else 'disabled')
        self.ai_ask_button.configure(state='disabled' if active else 'normal')
        self.ai_preview_button.configure(state='disabled' if active else 'normal')
        self.ai_cancel_button.configure(state='normal' if active and not self._ai_discarded else 'disabled')
        self.ai_apply_button.configure(state='normal' if self._ai_proposals and not busy and not active else 'disabled')
        for editor in self._ai_scope_editors:editor.configure(state='disabled' if active else 'normal')
        self.ai_key_status.set('OPENAI_API_KEY is available in this process.' if os.environ.get('OPENAI_API_KEY') else
                               'OPENAI_API_KEY is not set. Offline analysis and a configured local model remain available.')
        if not hasattr(self,'optimizer_run_button'):return
        dcm=bool(getattr(self,'_pgm_controls',{}).get('dcm_available'))
        mode=_AI_OPTIMIZER_MODES.get(self.optimizer_vars['mode'].get(),self.optimizer_vars['mode'].get())
        for key,editor in self._optimizer_editors.items():
            enabled=not busy and not (key=='energy_ev' and mode=='energy_c') and not (key=='energies_ev' and mode=='fixed_energy')
            if dcm and key in ('c_values','mode'):enabled=False
            editor.configure(state=('readonly' if key=='mode' else 'normal') if enabled else 'disabled')
        self.optimizer_resume_editor.configure(state='disabled' if busy else 'normal')
        for button in (self.optimizer_run_button,self.optimizer_open_button,self.optimizer_grid_button):
            button.configure(state='disabled' if busy else 'normal')
        if dcm:
            self.optimizer_run_button.configure(state='disabled')
            self.optimizer_grid_button.configure(state='disabled')
        self.optimizer_stop_button.configure(state='normal' if busy and getattr(self,'_worker_kind','scan')=='optimizer'
                                             and not getattr(self,'cancel_requested',False) else 'disabled')
        best=(getattr(self,'_optimizer_data',None) or {}).get('best')
        qualified=isinstance(best,dict) and best.get('qualified') and best.get('feasible')
        self.optimizer_apply_button.configure(state='normal' if qualified and not busy and not dcm else 'disabled')

    def _close_ai(self):
        self._ai_closed=True;self._ai_discarded=True
        cancel=getattr(self,'_ai_cancel_event',None)
        if cancel is not None:cancel.set()



# ============================================================================
# Desktop interface — all Tk / Matplotlib work stays on the main thread.
# ============================================================================
import signal as _gui_signal
import traceback as _gui_traceback
from datetime import datetime as _gui_datetime


def _workbench_path_caption(value):
    """Show the selected path verbatim, including Windows and UNC paths."""
    text='' if value is None else str(value)
    return text if text.strip() else 'No path selected.'


def _workbench_sideview_control_layout(width,wide_minimum=760,medium_minimum=520):
    """Keep geometry and diagnostic controls beside each other when space allows."""
    width=max(0,int(width))
    if width>=max(760,wide_minimum):
        return dict(columns=4,source=(0,0,1),display=(0,1,1),view=(0,2,1),
                    actions=(0,3,1),trace=(1,0,4),action_columns=2,trace_actions_inline=True)
    if width>=max(520,medium_minimum):
        return dict(columns=3,source=(0,0,1),display=(0,1,1),view=(0,2,1),
                    actions=(2,0,3),trace=(1,0,3),action_columns=4,trace_actions_inline=True)
    return dict(columns=2,source=(0,0,2),display=(1,0,1),view=(1,1,1),
                actions=(3,0,2),trace=(2,0,2),action_columns=2,trace_actions_inline=False)


_SCAN_SAMPLING_PRESETS = {'Standard': DEFAULT_CONFIG['rays_per_point'],
                         'Fine': 4*DEFAULT_CONFIG['rays_per_point']}
_SCAN_GRID_PRESETS = {'Quick': (50.,.40,.30,.10), 'Standard': (25.,.25,.60,.05),
                      'Fine': (DEFAULT_CONFIG['energy_step_ev'],DEFAULT_PGM_C_STEP,
                               DEFAULT_CONFIG['ml_bragg_wing_span_c'],DEFAULT_CONFIG['ml_bragg_wing_step_c'])}


def _workbench_parameter_layout(schema):
    """Keep the routine scan controls on the scan tabs and group the details."""
    groups = {'Files': [], 'Advanced': []}
    sections = {name: [] for name in ('Scan and optics','Source and harmonics','Survey refinement',
                                       'Adaptive limits','Workers and recovery')}
    quick = {'mode','optics_mode','energy_min_ev','energy_max_ev','energy_step_ev','front_width_mm','front_height_mm',
             'survey_max_ray_points','adaptive_rays'}
    relabel = {'max_jobs_per_ray_process':'Restart after N completed points',
               'max_retries_per_point':'Retries after RAY error',
               'checkpoint_interval':'Save cache every N completed points',
               'max_ray_processes':'Parallel scan workers',
               'ray_threads_per_worker':'RAY thread limit / worker'}
    for original in schema:
        spec = dict(original)
        key = spec['key']
        if key in quick:
            continue
        spec['label'] = relabel.get(key,spec.get('label',key))
        if key=='max_ray_processes':
            spec['help']=('Applies to RayUI and internal energy grids. Internal grids run one energy/c point per process within a CPU and RAM limit. '
                          'Auto starts with up to eight workers as a reference and tests higher counts up to '
                          'available physical CPU cores, subject to affinity, CPU quota and remaining work. '
                          'A higher count is kept only after comparable completed-work throughput improves by at least 5%. '
                          'The field shows 0 for Auto. Enter a positive '
                          'number to request that many workers manually. Starts and growth are paced against '
                          'observed available RAM; measured CPU or memory pressure can lower the current '
                          'target. A large predicted future packet does not by itself reduce every worker. '
                          'Live execution distinguishes the requested target, active jobs and admission waits.')
        elif key=='max_jobs_per_ray_process':
            spec['help']=('Completed energy/c points before restarting a RAY process. All adaptive passes at one '
                          'point use the same process. 1 releases RAY memory after every point; 0 keeps workers '
                          'running. Larger values reduce loading overhead but can retain memory longer. This '
                          'recovery policy remains useful for RAY versions with process or memory instability. '
                          'With 0, automatic memory-pressure recycling and worker downsizing still apply.')
        elif key=='rays_per_point':
            spec['help']=spec.get('help','')+' With Adaptive enabled, this is the initial pilot ray count; the entered value is preserved.'
        elif key=='ray_threads_per_worker':
            spec['help']=('Maximum OpenMP threads per RAY worker, passed through its child-process environment. '
                          '1 is the default for independent points in parallel. A positive value caps threads; '
                          '0 inherits the existing environment. This does not enable an internal RAY feature '
                          'or change RAY preferences. The observed RAY CPU load shows whether additional threads are used.')
        group = spec['group']
        if key.startswith('adaptive_'):
            sections['Adaptive limits'].append(spec)
        elif group == 'Files' and key in ('rml_path','output_dir'):
            groups['Files'].append(spec)
        elif group == 'Survey' or key == 'flux_map_decades_below_max':
            sections['Survey refinement'].append(spec)
        elif group == 'Source':
            sections['Source and harmonics'].append(spec)
        elif group in ('Execution','Advanced') or key == 'ray_executable':
            sections['Workers and recovery'].append(spec)
        else:
            sections['Scan and optics'].append(spec)
    return groups, sections


def _workbench_statistics_cells(row):
    """Readable exact-point diagnostics; absent legacy fields stay absent."""
    def number(key, digits=None, factor=1.):
        try:
            value = float(row.get(key)) * factor
            if not math.isfinite(value):
                return '—'
            return f'{value:,.0f}' if digits is None else f'{value:.{digits}g}'
        except (TypeError,ValueError,OverflowError):
            return '—'
    energy = row.get('energy_eV',row.get('energy_ev',row.get('energy')))
    c_value = row.get('c_value',row.get('cff',row.get('c'))) if row.get('c_applicable',True) else None
    normalized = dict(row,energy_ev=energy,c_value=c_value)
    def coordinate(key):
        try:return f'{float(normalized[key]):g}'
        except (TypeError,ValueError,KeyError):return '—'
    harmonic = row.get('harmonic')
    try:harmonic_label=f'H{int(harmonic):02d}'
    except (TypeError,ValueError,OverflowError):harmonic_label='—'
    return (coordinate('energy_ev'),coordinate('c_value'),
            harmonic_label,
            number('actual_number_rays'),number('launched_rays_total'),
            number('sample_incoming_rays'),number('sample_outgoing_rays'),number('flux_relative_error',3,100.),
            number('count_relative_error',3,100.),number('effective_sample_size'),
            number('adaptive_passes'),str(row.get('statistics_basis') or 'not recorded').replace('_',' '),
            str(row.get('statistics_status') or 'not recorded').replace('_',' '))


def _workbench_memory_model_readout(model):
    """Describe the controller's estimate and its completed-peak evidence."""
    if not isinstance(model,dict):return ''
    if model.get('admission_policy')=='measured':
        try:
            samples=max(0,int(model.get('measured_completed_samples',0)))
        except (TypeError,ValueError,OverflowError):samples=0
        if model.get('measured_estimate_basis')=='Size-adjusted resident peaks':
            try:
                probes=max(0,int(model.get('measured_active_margin_probes',0)))
            except (TypeError,ValueError,OverflowError):probes=0
            state=('checking one additional client' if probes else 'size-adjusted resident estimate')
            evidence=('estimate remains provisional' if samples else
                      'provisional live RSS; completed resident peak pending')
            return (f'RAM control: {state}\n'
                    f'Completed resident peaks: {samples:,} · {evidence}')
        evidence=('observed peak guidance' if samples else 'provisional live RSS; completed peak pending')
        return ('RAM control: observed headroom + paced starts\n'
                f'Completed OS peaks: {samples:,} · {evidence}')
    try:
        samples=max(0,int(model.get('completed_calibration_samples',0)))
    except (TypeError,ValueError,OverflowError):samples=0
    try:
        ceiling=max(0,int(model.get('downward_ray_ceiling',model.get('calibration_domain_max_rays',0))))
    except (TypeError,ValueError,OverflowError):ceiling=0
    # A running-process RSS sample is not evidence of a completed peak. Only
    # an explicit controller calibration flag with its supported ray domain
    # can describe the reduced estimate as calibrated.
    calibrated=model.get('calibrated') is True and samples>=3 and ceiling>0
    try:
        value=float(model.get('bytes_per_ray'))
        rate=f'{value:,.0f} B/ray' if math.isfinite(value) and value>0 else 'rate unknown'
    except (TypeError,ValueError,OverflowError):rate='rate unknown'
    state='calibrated estimate' if calibrated else 'conservative estimate'
    evidence=(f'valid through {ceiling:,} rays; larger points use fallback' if calibrated else
              'calibration pending' if samples<3 else 'reference estimate retained')
    return f'RAM model: {state} · {rate}\nVerified completed peaks: {samples:,} · {evidence}'


def _scan_input_identity(app):
    document = app._scan_rml_document() or {}
    return (app.variables['rml_path'].get().strip(), document.get('rml_sha256'))


def _scan_input_changed(app):
    started = getattr(app, '_scan_started_with', None)
    return started is not None and started != _scan_input_identity(app)


def _workbench_execution_readout(event,finished=False,outcome=None):
    """Format reported runtime observations without substituting setup guesses."""
    model=event.get('memory_model') if isinstance(event.get('memory_model'),dict) else {}
    measured=event.get('admission_policy',model.get('admission_policy'))=='measured'
    if event.get('engine')==_SCAN_INTERNAL:
        in_flight=0 if finished else event.get('in_flight',0)
        return (f"Internal · {in_flight} points in flight · target {event.get('recommended_workers',1)} · limit {event.get('worker_limit',1)}",
                'Separate Python processes trace independent energy/c points.',event.get('allocation_reason',''))
    def count(name,default=None):
        try:
            value=int(event.get(name,default))
            return f'{value:,}' if value>=0 else '—'
        except (TypeError,ValueError,OverflowError):return '—'
    def gib(name):
        try:
            value=float(event.get(name))
            return f'{value/(1024**3):.2f} GiB' if math.isfinite(value) and value>=0 else '—'
        except (TypeError,ValueError,OverflowError):return '—'
    automatic=event.get('automatic')
    mode='Auto' if automatic is True else 'Manual' if automatic is False else 'Execution'
    if finished:
        terminal=outcome if outcome in ('completed','cancelled','failed') else 'stopped'
        counts=(f'{mode} · scan {terminal} · active jobs: 0 · pool: 0\n'
                f'Last limit: {count("worker_limit")} · recommendation: {count("recommended_workers")}')
        if event.get('worker_state_basis')=='synchronous-worker-registry':
            counts=(f'{mode} · scan {terminal} · busy workers: 0 · RAY clients: 0\n'
                    f'Worker pool: 0 · last limit: {count("worker_limit")}')
    else:
        counts=(f'{mode} · active jobs: {count("active_jobs")} · pool: {count("pool_size")}\n'
                f'Limit: {count("worker_limit")} · recommended: {count("recommended_workers")}\n'
                f'Queued: {count("queued_points")} · RAM wait: {count("waiting_memory")} · retiring: {count("retiring_workers")}')
        if measured:
            desired=event.get('desired_workers',event.get('startup_workers'))
            requested=event.get('requested_workers',desired)
            if automatic is True:
                request=f'startup target: {count("desired_workers",desired)}'
                speed=event.get('throughput')
                if isinstance(speed,dict):
                    request=f'reference: {int(speed.get("reference_workers",8))} · CPU ceiling: {count("desired_workers",desired)}'
            else:
                request=f'requested: {count("requested_workers",requested)}'
            counts=(f'{mode} · {request} · target: {count("recommended_workers")}\n'
                    f'Active jobs: {count("active_jobs")} · pool: {count("pool_size")} · limit: {count("worker_limit")}\n'
                    f'Queued: {count("queued_points")} · admission wait: {count("waiting_memory")} · retiring: {count("retiring_workers")}')
            if event.get('worker_state_basis')=='synchronous-worker-registry':
                counts=(f'{mode} · {request} · target: {count("recommended_workers")}\n'
                        f'Worker pool: {count("pool_size")} · busy: {count("busy_workers")} · RAY clients: {count("native_client_count")}\n'
                        f'Loading: {count("loading_workers")} · tracing: {count("tracing_workers")} · RAM wait: {count("waiting_memory")}\n'
                        f'Queued: {count("queued_points")} · retiring: {count("retiring_workers")}')
                if 'idle_workers' in event:
                    counts+=f'\nBetween points: {count("idle_workers")} · closing clients: {count("closing_workers")}'
    try:
        value=float(event.get('observed_cpu_percent'))
        cpu=f'{value:.1f}%' if math.isfinite(value) and value>=0 else '—'
    except (TypeError,ValueError,OverflowError):cpu='—'
    resources=(f'{"Last" if finished else "Observed"} RAY CPU: {cpu} · 100% = one logical CPU\n'
               f'Available RAM: {gib("available_memory_bytes")} · RAY RSS: {gib("observed_ram_bytes")}\n'
               f'Reserved: {gib("reserved_memory_bytes")} · budget: {gib("planned_memory_budget_bytes")}')
    if measured:
        def model_gib(name):
            try:
                value=float(model.get(name))
                return f'{value/(1024**3):.2f} GiB' if math.isfinite(value) and value>=0 else '—'
            except (TypeError,ValueError,OverflowError):return '—'
        forecast_label=('total forecast' if model.get('measured_estimate_basis')=='Size-adjusted resident peaks'
                        else 'live forecast')
        resources=(f'{"Last" if finished else "Observed"} RAY CPU: {cpu} · 100% = one logical CPU\n'
                   f'Available RAM: {gib("available_memory_bytes")} · RAY RSS: {gib("observed_ram_bytes")}\n'
                   f'Keep free: {model_gib("measured_headroom_floor_bytes")} · {forecast_label}: {model_gib("measured_projected_bytes")}')
        if event.get('worker_state_basis')=='synchronous-worker-registry':
            age=_workbench_finite(event.get('resource_sample_age_s'))
            age_label=f' · sample {max(0.,age):.1f}s old' if math.isfinite(age) else ''
            first=f'{"Last" if finished else "Observed"} RAY CPU interval: {cpu}{age_label}'
            resources=first+'\n'+resources.split('\n',1)[1]
        if 'raw_admitted_bytes' in model or 'actual_allocation_budget_bytes' in model:
            resources+=(f'\nRaw guide: {model_gib("raw_admitted_bytes")} · '
                        f'budget: {model_gib("actual_allocation_budget_bytes")}')
        stage=event.get('memory_session_stage')
        if stage is not None:
            retained=event.get('memory_history_reused',event.get('history_reused')) is True
            resources+=f'\nScan stage: {stage} · memory history '+('retained' if retained else 'new scan evidence')
    model_text=_workbench_memory_model_readout(model)
    if model_text:resources+='\n'+model_text
    reason=str(event.get('reason') or '').strip()
    if not reason:
        reason=('Waiting for RAM admission; the controller has not reported a detailed reason.'
                if str(event.get('waiting_memory','0')).isdigit() and int(event.get('waiting_memory',0))>0 else
                'Waiting for controller measurements.')
    if measured:
        waiters=model.get('waiting_requests')
        if isinstance(waiters,list) and waiters:
            packets=[]
            for row in waiters[:3]:
                try:
                    number=int(row.get('requested_rays'))
                    if number>0:packets.append(f'{number:,}')
                except (AttributeError,TypeError,ValueError,OverflowError):continue
            if packets:reason+='\nWaiting packets [rays]: '+', '.join(packets)+(' …' if len(waiters)>3 else '')
        next_raw=_workbench_finite(model.get('raw_next_waiter_bytes'))
        if (math.isfinite(next_raw) and next_raw>=0 and
                (waiters or _workbench_finite(event.get('waiting_memory'),0.)>0)):
            reason+=f'\nNext packet raw guide: {next_raw/(1024**3):.2f} GiB'
    if event.get('pause_new_launches'):
        reason=('New starts/growth paused · ' if measured else 'New launches paused · ')+reason
    speed=event.get('throughput')
    if isinstance(speed,dict):
        message=str(speed.get('message') or '')
        if message and message not in reason:reason+='\n'+message
        reference=speed.get('reference')
        if isinstance(reference,dict):
            reason+=f'\nMeasured reference: {int(reference["workers"])} workers · {float(reference["rate"]):,.0f} source rays/s'
    return counts,resources,reason


def _workbench_trace_log_ready(event,history,now,interval_s=10.):
    """Throttle duplicate trace heartbeats without delaying status updates."""
    trace_id=event.get('trace_id')
    if event.get('command')!='trace' or not trace_id:
        return True
    worker=event.get('worker_id')
    key=worker if worker is not None else ('pid',event.get('pid'))
    previous=history.get(key)
    waiting=event.get('state')=='waiting'
    if (not waiting or previous is None or previous[0]!=trace_id
            or float(now)-previous[1]>=float(interval_s)):
        history[key]=(trace_id,float(now))
        return True
    return False


def _workbench_tooltip_bounds(widget, pointer):
    """Use the pointer's Windows monitor work area, or Tk's virtual desktop."""
    if sys.platform=='win32':
        try:
            import ctypes
            from ctypes import wintypes
            class Point(ctypes.Structure):
                _fields_=[('x',wintypes.LONG),('y',wintypes.LONG)]
            class Rect(ctypes.Structure):
                _fields_=[('left',wintypes.LONG),('top',wintypes.LONG),
                          ('right',wintypes.LONG),('bottom',wintypes.LONG)]
            class MonitorInfo(ctypes.Structure):
                _fields_=[('size',wintypes.DWORD),('monitor',Rect),('work',Rect),
                          ('flags',wintypes.DWORD)]
            api=ctypes.windll.user32
            api.MonitorFromPoint.argtypes=[Point,wintypes.DWORD]
            api.MonitorFromPoint.restype=wintypes.HANDLE
            api.GetMonitorInfoW.argtypes=[wintypes.HANDLE,ctypes.POINTER(MonitorInfo)]
            api.GetMonitorInfoW.restype=wintypes.BOOL
            monitor=api.MonitorFromPoint(Point(int(pointer[0]),int(pointer[1])),2)
            info=MonitorInfo();info.size=ctypes.sizeof(info)
            if monitor and api.GetMonitorInfoW(monitor,ctypes.byref(info)):
                return info.work.left,info.work.top,info.work.right,info.work.bottom
        except (AttributeError,OSError,TypeError,ValueError):
            pass
    root=widget.winfo_toplevel()
    left,top=root.winfo_vrootx(),root.winfo_vrooty()
    width=root.winfo_vrootwidth() or root.winfo_screenwidth()
    height=root.winfo_vrootheight() or root.winfo_screenheight()
    return left,top,left+width,top+height


def _workbench_tooltip_position(pointer_x, pointer_y, width, height, bounds,
                                help_rectangle=None, margin=8):
    """Place help beside the pointer, keeping it inside the current screen."""
    left, top, right, bottom = map(int, bounds)
    width, height = int(width), int(height)
    x, y = int(pointer_x)+12, int(pointer_y)+16
    if x+width > right-margin:
        x = int(pointer_x)-width-12
    if y+height > bottom-margin:
        y = int(pointer_y)-height-16
    x = max(left+margin, min(x, max(left+margin, right-margin-width)))
    y = max(top+margin, min(y, max(top+margin, bottom-margin-height)))
    if help_rectangle is not None:
        hx1, hy1, hx2, hy2 = map(int, help_rectangle)
        overlaps = x < hx2 and x+width > hx1 and y < hy2 and y+height > hy1
        if overlaps:
            below, above = hy2+12, hy1-height-12
            if below+height <= bottom-margin:
                y = below
            elif above >= top+margin:
                y = above
    return int(x), int(y)


def _workbench_dialog_position(anchor, width, height, bounds, margin=8):
    """Align the dialog to its button inside that monitor's working area."""
    bx,by,_,button_bottom = anchor
    left,top,right,bottom = bounds
    x = max(left+margin,min(bx,right-margin-width))
    y = button_bottom+margin
    if y+height > bottom-margin and by-height-margin >= top+margin:
        y = by-height-margin
    y = max(top+margin,min(y,bottom-margin-height))
    return int(x),int(y)


def _set_workbench_window_position(window, x, y):
    window.geometry(f'{x:+d}{y:+d}')
    if sys.platform=='win32':
        # Tk interprets negative offsets relative to the screen edge. Use
        # absolute desktop coordinates on Windows, also on left/upper screens.
        try:
            import ctypes
            from ctypes import wintypes
            window.update_idletasks()
            api=ctypes.windll.user32
            api.GetAncestor.argtypes=[wintypes.HWND,wintypes.UINT]
            api.GetAncestor.restype=wintypes.HWND
            api.SetWindowPos.argtypes=[wintypes.HWND,wintypes.HWND,ctypes.c_int,
                                      ctypes.c_int,ctypes.c_int,ctypes.c_int,wintypes.UINT]
            api.SetWindowPos.restype=wintypes.BOOL
            handle=api.GetAncestor(window.winfo_id(),2) or window.winfo_id()
            api.SetWindowPos(handle,None,x,y,0,0,0x0015)
        except (AttributeError,OSError,TypeError,ValueError,tk.TclError):
            pass


def _dialog_px(widget, logical):
    """Scale a length specified at 96 dpi once, just like Tk point fonts."""
    return round(widget.winfo_fpixels('1i') * logical / 96.)


def _dialog_limits(widget, bounds):
    left, top, right, bottom = bounds
    return (max(1, right-left-16-_dialog_px(widget, 20)),
            max(1, bottom-top-16-_dialog_px(widget, 52)))


def _size_reading_window(window, owner, width, height):
    x = owner.winfo_rootx() + owner.winfo_width()//2
    y = owner.winfo_rooty() + owner.winfo_height()//2
    limits = _dialog_limits(owner, _workbench_tooltip_bounds(owner,(x,y)))
    w, h = (min(_dialog_px(owner, size), limit) for size, limit in zip((width,height),limits))
    window.geometry(f'{w}x{h}')


def _scroll_dialog(popup):
    form = _WorkbenchScrollForm(popup, auto_hide_scrollbar=True)
    form.frame.pack(fill='both', expand=True)
    popup.scroll_form = form
    return form.body


def _show_workbench_anchored_dialog(popup, button, *, modal=True):
    popup.update_idletasks()
    x,y = button.winfo_rootx(),button.winfo_rooty()
    width,height = button.winfo_width(),button.winfo_height()
    bounds = _workbench_tooltip_bounds(button,(x+width//2,y+height//2))
    max_width, max_height = _dialog_limits(button, bounds)
    if form := getattr(popup, 'scroll_form', None):
        # Re-measure every time, including on a second monitor. Account for
        # any persistent header and Done button outside the scrolling area.
        extra = popup.winfo_reqheight() - form.canvas.winfo_reqheight()
        w, h = form.body.winfo_reqwidth(), form.body.winfo_reqheight()
        if form.frame.master is not popup:
            w = max(w, _dialog_px(button,560))
            h = _dialog_px(button,400)
        frame_width = popup.winfo_reqwidth() - form.canvas.winfo_reqwidth()
        form.canvas.configure(width=max(1,min(w, max_width-frame_width-_dialog_px(button,16))),
                              height=max(1,min(h, max_height-extra)))
        popup.update_idletasks()
    popup.maxsize(max_width, max_height)
    position = _workbench_dialog_position((x,y,x+width,y+height),
        min(max_width,popup.winfo_reqwidth())+_dialog_px(button,12),
        min(max_height,popup.winfo_reqheight())+_dialog_px(button,40),bounds)
    _set_workbench_window_position(popup,*position)
    popup.deiconify()
    if modal:
        popup.grab_set()
    popup.focus_set()


def _parameter_icon(button, kind):
    """Small DPI-scaled Tk icons, independent of symbol fonts and packaged assets."""
    size = max(16, int(button.winfo_fpixels('13p')))
    image = tk.PhotoImage(master=button, width=size, height=size)
    def rect(x, y, w, h, color=paint.AMBER):
        image.put(color, to=tuple(round(v*size/16) for v in (x,y,x+w,y+h)))
    if kind == 'grid':
        for x in (1,6,11):
            for y in (1,6,11):
                rect(x,y,4,4)
    elif kind == 'aperture':
        for x in (0,12):
            rect(x,2,4,12)
        for y in (2,11):
            rect(4,y,8,3)
        rect(6,7,4,2,paint.AMBER)
    elif kind == 'rays':
        for x in range(1,15):
            for slope in (-1,0,1):
                rect(x,7+slope*(x//2),1,2)
    else:
        for x, y in ((4,2),(10,7),(6,12)):
            rect(1,y,14,2)
            rect(x-1,y-1,4,4)
    button.configure(image=image, compound='left')
    button._parameter_icon_kind = kind
    button._parameter_icon = image


def _parameter_help(editor, text, label=None):
    """Use the same definition on the value and its visible label."""
    _WorkbenchTooltip(editor, text)
    if label is not None:
        _WorkbenchTooltip(label, text)


class _EnergyInputError(ValueError):
    def __init__(self, field, message):
        super().__init__(message)
        self.field = field


def _energy_input_number(value, field, label, *, above=0.):
    try:
        number = float(str(value).strip().replace(',', '.'))
    except (ValueError, TypeError):
        number = math.nan
    if not math.isfinite(number) or number <= above:
        raise _EnergyInputError(field, f'Enter {label} greater than {above:g}.')
    return number


def _flow_workbench_buttons(frame, buttons):
    available = frame.winfo_width()
    if available < 2:
        return
    x = y = row_height = 0
    for button in buttons:
        width = min(button.winfo_reqwidth(),available)
        height = button.winfo_reqheight()
        if x and x+width > available:
            x = 0
            y += row_height+5
            row_height = 0
        button.place(x=x,y=y,width=width)
        x += width+5
        row_height = max(row_height,height)
    # Tk 8.6 can return a Tcl screen-distance object for ttk.Frame.height.
    if frame.winfo_pixels(frame.cget('height')) != y+row_height:
        frame.configure(height=y+row_height)


class _WorkbenchTooltip:
    """Delayed hover help for workbench parameters and actions."""
    _active = None
    DELAY_MS = 650

    def __init__(self, widget, text):
        self.widget, self.text = widget, text
        widget._workbench_tooltip = self
        self.window = self.job = self._watch_job = None
        self._inside = False
        widget.bind('<Enter>', self._enter, add='+')
        for event in ('<Leave>', '<ButtonPress>', '<MouseWheel>', '<Button-4>',
                      '<Button-5>', '<Unmap>'):
            widget.bind(event, self._leave, add='+')
        widget.bind('<Destroy>', self._destroyed, add='+')

    @classmethod
    def dismiss_active(cls):
        if cls._active is not None:
            cls._active._leave()

    def _enter(self, _event=None):
        if type(self)._active is not None and type(self)._active is not self:
            type(self)._active._leave()
        self._leave()
        self._inside = True
        type(self)._active = self
        self.job = self.widget.after(self.DELAY_MS, self._show)

    def _pointer_is_over_help(self):
        if not self._inside or not self.widget.winfo_exists() or not self.widget.winfo_viewable():
            return False
        px, py = self.widget.winfo_pointerxy()
        return self.widget.winfo_containing(px, py) is self.widget

    def _show(self):
        self.job = None
        try:
            if type(self)._active is not self or not self._pointer_is_over_help():
                self._leave()
                return
            px, py = self.widget.winfo_pointerxy()
            bounds = _workbench_tooltip_bounds(self.widget,(px,py))
            self.window = window = tk.Toplevel(self.widget)
            window.withdraw()
            window.overrideredirect(True)
            window.attributes('-topmost', True)
            label = tk.Label(window, text=self.text, background=paint.FIELD,
                             foreground=paint.INK, justify='left',
                             wraplength=max(100,min(380,bounds[2]-bounds[0]-40)),
                             padx=12, pady=9,
                             font="TkDefaultFont")
            label.pack()
            window.update_idletasks()
            hx, hy = self.widget.winfo_rootx(), self.widget.winfo_rooty()
            rectangle = (hx, hy, hx+self.widget.winfo_width(), hy+self.widget.winfo_height())
            x, y = _workbench_tooltip_position(px, py, window.winfo_reqwidth(),
                                             window.winfo_reqheight(), bounds, rectangle)
            if sys.platform == 'win32':
                # Tk can adjust the position when it maps the native window.
                window.attributes('-alpha', 0.)
                window.deiconify()
                _set_workbench_window_position(window,x,y)
                window.attributes('-alpha', 1.)
            else:
                _set_workbench_window_position(window,x,y)
                window.deiconify()
            self._watch_job = self.widget.after(120, self._watch_pointer)
        except tk.TclError:
            self._leave()

    def _watch_pointer(self):
        self._watch_job = None
        try:
            if self.window is None or not self._pointer_is_over_help():
                self._leave()
                return
            self._watch_job = self.widget.after(120,self._watch_pointer)
        except tk.TclError:
            self._leave()

    def _destroyed(self, event=None):
        if event is None or getattr(event,'widget',self.widget) is self.widget:
            self._leave()

    def _leave(self, _event=None):
        self._inside = False
        for attribute in ('job','_watch_job'):
            pending = getattr(self,attribute,None)
            setattr(self,attribute,None)
            if pending is not None:
                try:
                    self.widget.after_cancel(pending)
                except tk.TclError:
                    pass
        window, self.window = self.window, None
        if window is not None:
            try:
                window.destroy()
            except tk.TclError:
                pass
        if type(self)._active is self:
            type(self)._active = None


def _dashboard_symbol(parent, key, ink, paper):
    """Small drawn icons use the same stroke width on Windows and Linux."""
    canvas = tk.Canvas(parent,width=30,height=30,bg=paper,highlightthickness=0,bd=0)
    def stroke(*xy):
        canvas.create_line(*xy,fill=ink,width=1.8,capstyle='round',joinstyle='round')
    def ring(*box):
        canvas.create_oval(*box,outline=ink,width=1.6)
    if key in ('rml','log'):
        stroke(8,4,19,4,23,9,23,25,8,25,8,4)
        stroke(18,4,18,10,23,10)
        stroke(11,14,19,14)
        stroke(11,18,20,18)
        if key=='log': stroke(11,22,16,22)
    elif key=='history':
        ring(5,5,25,25)
        stroke(15,9,15,15,20,18)
    elif key=='source':
        stroke(3,15,7,15,10,7,14,23,18,7,21,20,24,14,27,14)
    elif key=='broadband':
        for y in (6,14,24): stroke(4,16,12,14,25,y)
        stroke(11,20,14,8)
    elif key=='misalignment':
        ring(6,6,24,24)
        stroke(15,3,15,10); stroke(15,20,15,27)
        stroke(3,15,10,15); stroke(20,15,27,15)
        stroke(13,17,18,12)
    elif key=='heatload':
        for box in ((3,7,27,23),(7,10,23,20),(12,13,18,17)): ring(*box)
    elif key=='sideview':
        stroke(3,21,10,21,19,10,27,10)
        stroke(6,23,14,17)
        stroke(15,13,23,7)
    elif key=='monodesign':
        stroke(4,17,10,17,15,12,22,12,27,8)
        stroke(8,21,15,14)
        stroke(18,16,24,10)
        for x,y in ((19,13),(21,15),(23,17)):
            stroke(x,y,x+2,y-2)
    elif key=='2d':
        stroke(5,5,5,24,26,24)
        stroke(7,21,11,19,15,8,18,10,21,17,25,20)
    elif key=='map':
        for j in range(3):
            for i in range(3):
                x,y=5+i*7,5+j*7
                canvas.create_rectangle(x,y,x+5,y+5,outline=ink,fill=ink if i==j else paper)
    elif key=='setup':
        for y,x in ((7,11),(15,20),(23,14)):
            stroke(4,y,x-2,y);stroke(x+2,y,26,y);ring(x-2,y-2,x+2,y+2)
    elif key=='statistics':
        stroke(4,25,26,25)
        for x,h in ((6,17),(13,10),(20,5)):
            canvas.create_rectangle(x,h,x+4,22,fill=ink,outline='')
    elif key=='cpu':
        canvas.create_rectangle(8,8,22,22,outline=ink,width=1.8)
        for k in (10,15,20):
            stroke(k,4,k,7);stroke(k,23,k,26);stroke(4,k,7,k);stroke(23,k,26,k)
    elif key=='optimizer':
        ring(4,4,24,24);ring(9,9,19,19);stroke(14,14,26,4)
    else:
        stroke(4,6,26,6,26,21,14,21,8,26,8,21,4,21,4,6)
        for x in (9,15,21): canvas.create_oval(x-1,12,x+1,14,outline=ink,fill=ink)
    return canvas


class _WorkbenchScrollForm:
    def __init__(self, parent, *, auto_hide_scrollbar=False):
        self.frame = ttk.Frame(parent, style='Card.TFrame')
        self.canvas = tk.Canvas(self.frame, background=paint.PANEL, borderwidth=0,
                                highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.frame, orient='vertical', command=self.canvas.yview)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(0, weight=1)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        scrollbar.grid(row=0, column=1, sticky='ns')
        if auto_hide_scrollbar:
            def update_scrollbar(first, last):
                scrollbar.set(first, last)
                visible = float(first) > 0.0 or float(last) < 1.0
                if visible and not scrollbar.winfo_manager():
                    scrollbar.grid()
                elif not visible and scrollbar.winfo_manager():
                    scrollbar.grid_remove()
            self.canvas.configure(yscrollcommand=update_scrollbar)
        else:
            self.canvas.configure(yscrollcommand=scrollbar.set)
        self.body = ttk.Frame(self.canvas, style='Card.TFrame', padding=(15, 13, 13, 20))
        self.body._workbench_scroll_form = self
        win = self.canvas.create_window((0, 0), window=self.body, anchor='nw')
        self.window_id = win
        self.body.bind('<Configure>', self._sync_scrollregion)
        self.canvas.bind('<Configure>', self._sync_scrollregion)
        window = self.frame.winfo_toplevel()
        bindings = [(event, window.bind(event, self._wheel, add='+'))
                    for event in ('<MouseWheel>', '<Button-4>', '<Button-5>')]
        bindings.append(('<FocusIn>', window.bind('<FocusIn>', self._focus_visible, add='+')))

        def detach(_event):
            for event, binding in bindings:
                try:
                    window.unbind(event, binding)
                except tk.TclError:
                    pass

        self.frame.bind('<Destroy>', detach, add='+')

    def _sync_scrollregion(self, event):
        # A short scroll region can let Tk shift the form below the viewport
        # origin, particularly when switching from curves to maps.
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if event.widget is self.canvas:
            self.canvas.itemconfigure(self.window_id, width=width)
        content = self.body.winfo_height()
        self.canvas.configure(scrollregion=(0, 0, width, max(content, height)))
        if content <= height or self.canvas.canvasy(0) < 0:
            self.canvas.yview_moveto(0)

    def _focus_visible(self, event):
        target = event.widget
        if not isinstance(target, (ttk.Entry, ttk.Combobox, ttk.Button, ttk.Checkbutton,
                                   ttk.Radiobutton, tk.Entry, tk.Button)):
            return
        parent = target.master
        while parent is not None:
            if parent == self.body:
                if self.frame.winfo_viewable():
                    self.reveal(target)
                return
            parent = getattr(parent, 'master', None)

    def bind_combobox(self, widget):
        # ttk's class binding changes a collapsed combobox selection before a
        # bind_all handler runs. Intercept on the widget itself, scroll the
        # form, and stop propagation before a beamline setting can be changed.
        # The posted dropdown list is a separate widget and keeps its own wheel
        # behavior, so choosing entries there remains deliberate.
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            widget.bind(event,self._combobox_wheel,add='+')

    def reveal(self, widget):
        self.canvas.update_idletasks()
        region = self.canvas.bbox('all')
        if not region or region[3] <= self.canvas.winfo_height():
            return
        top = self.canvas.canvasy(0)
        position = top + widget.winfo_rooty() - self.canvas.winfo_rooty()
        if position < top or position + widget.winfo_height() > top + self.canvas.winfo_height():
            self.canvas.yview_moveto(max(0., (position - 12) / region[3]))

    def _combobox_wheel(self, event):
        self._wheel(event)
        # Windows can route wheel input to a focused control even when the
        # pointer is elsewhere. Never let that reach the combobox class action.
        return 'break'

    def _wheel(self, event):
        _WorkbenchTooltip.dismiss_active()
        if isinstance(getattr(event, 'widget', None), str):
            return
        try:
            target = self.frame.winfo_containing(event.x_root, event.y_root)
            inside = False
            while target is not None:
                if target == self.frame:
                    inside = True
                    break
                target = getattr(target, 'master', None)
            if not inside or not self.frame.winfo_viewable():
                return
            delta = (-3 if getattr(event, 'num', None) == 4 else
                     3 if getattr(event, 'num', None) == 5 else
                     -int(event.delta / 120) if abs(event.delta) >= 120 else -int(event.delta))
            if self.body.winfo_height() > self.canvas.winfo_height():
                self.canvas.yview_scroll(delta, 'units')
            return 'break'
        except (tk.TclError, KeyError):
            return


class _WorkbenchPlotPanel:
    def __init__(self, parent, *, toolbar_palette=True):
        self.toolbar_palette = toolbar_palette
        self.frame = ttk.Frame(parent, style='Card.TFrame')
        self.frame.pack(fill='both', expand=True)
        self.figure = self.canvas = self.toolbar = None
        self._resize_job=None
        self.live_scale_state = {}
        self._plot_identity = None
        self._auto_views = {}
        self._user_views = {}
        self.placeholder = ttk.Label(self.frame, text='Choose a beamline, then run a scan in either energy view.\n'
                                     'You can also open a saved result.',
                                     style='Muted.TLabel', justify='center', anchor='center')
        self.placeholder.pack(fill='both', expand=True)
        self.frame.bind('<Configure>',self._queue_canvas_size,add='+')

    def _queue_canvas_size(self,event=None):
        if self.placeholder is not None and event is not None:
            width = max(80, event.width-22)
            if int(self.placeholder.cget('wraplength') or 0) != width:
                self.placeholder.configure(wraplength=width)
        if self.canvas is None or self.figure is None:return
        if self._resize_job is not None:
            try:self.frame.after_cancel(self._resize_job)
            except tk.TclError:pass
        try:self._resize_job=self.frame.after_idle(self._sync_canvas_size)
        except tk.TclError:self._resize_job=None

    def _sync_canvas_size(self):
        self._resize_job=None
        if self.canvas is None or self.figure is None:return
        try:
            widget=self.canvas.get_tk_widget();width,height=widget.winfo_width(),widget.winfo_height()
            if width<80 or height<80:return
            dpi=float(self.figure.dpi);current=self.figure.get_size_inches()
            if abs(current[0]*dpi-width)<2. and abs(current[1]*dpi-height)<2.:return
            # Notify responsive plots as well as resizing the Tk image. A direct
            # set_size_inches would skip their resize_event on DPI changes.
            from .ui_scaling import fit_tk_canvas_to_widget
            fit_tk_canvas_to_widget(self.canvas, visible_only=False)
        except (tk.TclError,AttributeError,TypeError,ValueError):return

    def replace(self, figure):
        from beamline_core.ui_controls import WorkbenchPlotToolbar
        from beamline_core.ui_scaling import WorkbenchFigureCanvasTkAgg
        # Figures produced by specialized tabs may use a fixed export-oriented
        # size.  Fit every embedded view to its actual pane before creating the
        # Tk canvas; otherwise a multi-panel source view can extend beneath the
        # adjacent results table or beyond the window on high-DPI displays.
        try:
            figure.set_size_inches(self._viewport_inches(figure.dpi),forward=False)
        except (AttributeError,TypeError,ValueError):
            pass
        if figure is self.figure and self.canvas is not None:
            self.canvas.draw_idle()
            self._queue_canvas_size()
            return
        if self.placeholder is not None:
            self.placeholder.destroy()
            self.placeholder = None
        if self.canvas is not None:
            # Figure.clear() calls canvas.toolbar.update(). Detach it before
            # destroying Tk controls, otherwise the next c-slider update tries
            # to configure toolbar buttons that no longer exist.
            self.canvas.toolbar = None
            for attribute in ('_idle_draw_id', '_event_loop_id'):
                pending = getattr(self.canvas, attribute, None)
                if pending:
                    try:
                        self.canvas.get_tk_widget().after_cancel(pending)
                    except tk.TclError:
                        pass
                    setattr(self.canvas, attribute, None)
            if self.toolbar is not None:
                for attribute in ('_id_press', '_id_release', '_id_drag'):
                    connection = getattr(self.toolbar, attribute, None)
                    if connection is not None:
                        self.canvas.mpl_disconnect(connection)
                self.toolbar.destroy()
            self.canvas.get_tk_widget().destroy()
        if self.figure is not None:
            self.figure.clear()
        self.figure = figure
        self.canvas = WorkbenchFigureCanvasTkAgg(figure, master=self.frame)
        self.toolbar = WorkbenchPlotToolbar(self.canvas, self.frame, palette=self.toolbar_palette)
        self.toolbar.update()
        self.toolbar.pack(side='bottom', fill='x')
        self.canvas.get_tk_widget().pack(side='top', fill='both', expand=True)
        self.canvas.get_tk_widget().bind('<Configure>',self._queue_canvas_size,add='+')
        self.canvas.draw_idle()
        self._queue_canvas_size()

    def reset_view(self):
        self.live_scale_state = {}
        self._plot_identity = None
        self._auto_views = {}
        self._user_views = {}

    def _viewport_inches(self,dpi=100.):
        width,height=1000.,700.
        try:
            w,h=self.frame.winfo_width(),self.frame.winfo_height()
            if w>100 and h>100:
                bar=self.toolbar.winfo_height() if self.toolbar is not None else 32
                width,height=float(w),float(max(160,h-max(30,bar)))
        except Exception:
            pass
        return width/dpi,height/dpi

    def make_figure(self):
        return Figure(figsize=self._viewport_inches(),dpi=100)

    @staticmethod
    def _data_axes(figure):
        return {axis.get_gid():axis for axis in figure.axes
                if axis.get_gid() and not axis.get_gid().startswith('colorbar_')}

    def redraw(self,builder,identity):
        """Update one persistent Tk canvas and preserve deliberate user zoom."""
        toolbar=getattr(self,'toolbar',None)
        if toolbar is not None and any(getattr(toolbar,key,None) is not None
                                       for key in ('_pan_info','_zoom_info')):
            return False
        same=identity==getattr(self,'_plot_identity',None)
        if not same:
            self.reset_view()
        elif self.figure is not None:
            for key,axis in self._data_axes(self.figure).items():
                current=(tuple(axis.get_xlim()),tuple(axis.get_ylim()),axis.get_xscale(),axis.get_yscale())
                automatic=self._auto_views.get(key)
                if automatic is None:
                    continue
                changed=[not np.allclose(current[index],automatic[index],rtol=1e-9,atol=1e-12)
                         for index in (0,1)]
                if not any(changed):
                    self._user_views.pop(key,None)
                else:
                    self._user_views[key]=(*current,*changed)
        figure=self.figure if self.figure is not None else self.make_figure()
        figure.set_size_inches(self._viewport_inches(figure.dpi),forward=False)
        canvas=getattr(self,'canvas',None)
        # Figure.clear() otherwise resets the navigation toolbar repeatedly
        # while new axes are being constructed. Widgets stay alive throughout.
        if canvas is not None:
            canvas.toolbar=None
        try:
            rendered=builder(figure,self.live_scale_state)
        finally:
            if canvas is not None:
                canvas.toolbar=toolbar
        if rendered is not figure:
            raise ValueError('The plot renderer must reuse its supplied Figure.')
        axes=self._data_axes(figure)
        self._auto_views={key:(tuple(axis.get_xlim()),tuple(axis.get_ylim()),axis.get_xscale(),axis.get_yscale())
                          for key,axis in axes.items()}
        if canvas is None:
            self.replace(figure)
            toolbar=self.toolbar
        if toolbar is not None:
            toolbar.update()
            toolbar.push_current()
        restored=False
        for key,view in self._user_views.items():
            axis=axes.get(key)
            if axis is None:
                continue
            if view[4] and axis.get_xscale()==view[2]:axis.set_xlim(view[0])
            if view[5] and axis.get_yscale()==view[3]:axis.set_ylim(view[1])
            restored=True
        if restored and toolbar is not None:
            toolbar.push_current()
        self._plot_identity=identity
        self.figure=figure
        self.canvas.draw_idle()
        return True


def _workbench_field_label(key):
    spec = FIELD_SPECS.get(key, {})
    if isinstance(spec, dict):
        return spec.get('label', key)
    if isinstance(spec, (tuple, list)) and spec:
        return str(spec[0])
    return str(spec or key)

def _workbench_settings_path():
    """Per-user preferences; explicit override makes desktop tests isolated."""
    from beamline_core.paths import settings_path
    return settings_path()


def _workbench_cpu_list(values):
    values = sorted(set(int(value) for value in (values or [])))
    if not values:
        return '—'
    ranges = []
    first = previous = values[0]
    for value in values[1:] + [None]:
        if value is not None and value == previous + 1:
            previous = value
            continue
        ranges.append(str(first) if first == previous else f'{first}–{previous}')
        if value is not None:
            first = previous = value
    return ', '.join(ranges)


def _workbench_metric_text(value, digits=1):
    number = _workbench_finite(value)
    return f'{number:.{digits}f}' if math.isfinite(number) else '…'


def _workbench_cpu_history_gap(samples):
    """Allow normal sampler cost without mistaking an outage for its cadence."""
    intervals=[];durations=[]
    for sample in samples:
        interval=_workbench_finite(sample.get('sampling_interval_s'))
        duration=_workbench_finite(sample.get('sample_duration_s'))
        if math.isfinite(interval) and interval>0 and math.isfinite(duration) and duration>=0:
            intervals.append(interval);durations.append(duration)
    if not intervals:return 1.75
    cadence=float(np.median(intervals))+float(np.median(durations))
    return max(1.75,min(5.,1.75*cadence))


def _workbench_cpu_history_heat(samples, cpu_ids, current, history_seconds=180,
                                columns=1441, maximum_gap_s=None):
    """Interpolate time within each measured CPU row, preserving unknown gaps.

    Raw samples are never changed. Interpolation is restricted to consecutive,
    finite observations no more than maximum_gap_s apart. New monitor records
    report their nominal wait and sampling cost; these permit bounded cadence
    adjustment, while legacy records keep the 1.75-second limit. Every actual
    observation is drawn in its nearest display bin, even without a neighbour.
    No sampling outage is filled, and CPU IDs remain separate categorical rows.
    """
    columns = max(2,min(2161,int(columns)))
    grid = np.linspace(-float(history_seconds),0.,columns)
    samples=list(samples)
    maximum_gap_s=(_workbench_cpu_history_gap(samples) if maximum_gap_s is None
                   else max(0.,float(maximum_gap_s)))
    rows = [int(cpu) for cpu in cpu_ids]
    heat = np.full((max(1,len(rows)),columns),np.nan)
    records = []
    for sample in samples:
        stamp = _workbench_finite(sample.get('timestamp'))
        if not math.isfinite(stamp):
            continue
        age = stamp-float(current)
        if age>0:
            continue
        values = {int(cpu):_workbench_finite(value) for cpu,value in
                  zip(sample.get('cpu_ids',[]),sample.get('per_cpu_percent',[]))}
        records.append((age,values))
    records.sort(key=lambda item:item[0])
    for row,cpu in enumerate(rows):
        previous = None
        observed=[]
        for age,values in records:
            value = values.get(cpu,math.nan)
            if not math.isfinite(value):
                previous = None
                continue
            if grid[0]<=age<=grid[-1]:
                anchor=int(np.clip(round((age-grid[0])/(grid[1]-grid[0])),0,columns-1))
                observed.append((anchor,value))
            if previous is not None:
                before,old_value = previous
                elapsed = age-before
                if 0<elapsed<=maximum_gap_s:
                    start = int(np.searchsorted(grid,before,side='left'))
                    stop = int(np.searchsorted(grid,age,side='right'))
                    heat[row,start:stop] = old_value+(value-old_value)*(grid[start:stop]-before)/elapsed
            previous = age,value
        # Rasterize actual measurements last so interpolation cannot erase or
        # alter a rounded observation. Only one display pixel is claimed.
        for anchor,value in observed:heat[row,anchor]=value
    return grid,heat


def _workbench_resource_chart_height(viewport_height,header_height,table_height,dpi=100):
    """Keep the chart rows legible within the scrollable pane."""
    minimum = round(7.6 * dpi)
    available = int(viewport_height)-int(header_height)-int(table_height)-12
    return max(minimum,min(1600,available))


def _workbench_cpu_tick_positions(cpu_count,axis_height_px):
    count=max(0,int(cpu_count))
    if not count:return []
    labels=min(count,max(2,min(12,int(max(0.,float(axis_height_px))//18))))
    return sorted(set(int(round(value)) for value in np.linspace(0,count-1,labels)))


def _workbench_resource_summary(sample,current=None):
    """CPU, RSS and client/process counts come from this one OS sample."""
    processes=int(sample.get('ray_process_count',sample.get('ray_count',0)) or 0)
    clients=sample.get('ray_client_count',sample.get('ray_root_count'))
    if clients is None:
        counts=f'{processes} RAY OS processes'
    else:
        clients=int(clients or 0)
        counts=f'{clients} RAY '+('client' if clients==1 else 'clients')+f' · {processes} OS processes'
    current=time.monotonic() if current is None else float(current)
    stamp=_workbench_finite(sample.get('sample_finished_s',sample.get('timestamp')))
    age=max(0.,current-stamp) if math.isfinite(stamp) else math.nan
    age_text=f' · sample {age:.1f}s old' if math.isfinite(age) and age<100 else ''
    return (f'{counts} · RAY {_workbench_metric_text(sample.get("ray_cpu_percent"))} % CPU · '
            f'{_workbench_metric_text(sample.get("ray_rss_mb"),0)} MiB RSS{age_text}')


def _workbench_resource_figure(figsize=(12,7.6),dpi=100):
    """Reserve separate legend rows instead of shrinking data under PID lists."""
    figure=Figure(figsize=figsize,dpi=dpi,layout='constrained')
    grid = figure.add_gridspec(5,2,height_ratios=(1.25,1.,.52,1.,.38))
    axes = (figure.add_subplot(grid[0,:]),figure.add_subplot(grid[1,0]),
            figure.add_subplot(grid[1,1]),figure.add_subplot(grid[3,0]),
            figure.add_subplot(grid[3,1]))
    legends = (figure.add_subplot(grid[2,0]),figure.add_subplot(grid[2,1]),
               figure.add_subplot(grid[4,0]),figure.add_subplot(grid[4,1]))
    for axis in legends:axis.set_axis_off()
    return figure,axes,legends


class _WorkbenchResourcePane:
    """Bounded telemetry history; only the Tk thread touches these artists."""
    HISTORY_SECONDS = 180

    def __init__(self, parent):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.frame = ttk.Frame(parent, style='Card.TFrame')
        self.frame.pack(fill='both', expand=True)
        self.scroller=tk.Canvas(self.frame,background=paint.PANEL,highlightthickness=0,borderwidth=0)
        self.vertical_scroll=ttk.Scrollbar(self.frame,orient='vertical',command=self.scroller.yview)
        self.scroller.configure(yscrollcommand=self.vertical_scroll.set)
        self.vertical_scroll.pack(side='right',fill='y')
        self.scroller.pack(side='left',fill='both',expand=True)
        self.content=ttk.Frame(self.scroller,style='Card.TFrame')
        self._content_window=self.scroller.create_window((0,0),window=self.content,anchor='nw')
        top = ttk.Frame(self.content, style='Card.TFrame', padding=(12,9))
        self._header=top
        top.pack(fill='x')
        self.summary = tk.StringVar(value='Starting live resource monitoring…')
        self.note = tk.StringVar(value='100% process CPU = one logical processor. Per-core values include all system activity.')
        summary_row=ttk.Frame(top,style='Card.TFrame')
        summary_row.pack(fill='x')
        ttk.Button(summary_row,text='Process table ↓',style='Compact.TButton',
                   command=self._show_process_table).pack(side='right',padx=(8,0))
        map_control(summary_row).pack(side='right', padx=4)
        self._summary_label=ttk.Label(summary_row,textvariable=self.summary,style='Section.TLabel',wraplength=1000)
        self._summary_label.pack(side='left',fill='x',expand=True)
        self._summary_label.bind('<Configure>',lambda event:self._summary_label.configure(
            wraplength=max(180,event.width)))
        self._note_label=ttk.Label(top,textvariable=self.note,style='Muted.TLabel',wraplength=1000)
        self._note_label.pack(fill='x',pady=(4,0))
        self.figure,axes,self.legend_axes=_workbench_resource_figure()
        self.core_axis,self.process_axis,self.memory_axis,self.used_cpu_axis,self.used_rays_axis=axes
        self.core_image = self.core_axis.imshow(np.full((1,1441),np.nan), origin='lower',
            aspect='auto', interpolation='nearest', cmap=map_cmap().with_extremes(bad=paint.FIELD), vmin=0, vmax=100,
            extent=(-180,0,-0.5,0.5))
        self.figure.colorbar(self.core_image, ax=self.core_axis, label='Utilization [%]', pad=0.015, fraction=0.025)
        self.core_axis.set(title='System load per available logical processor', ylabel='CPU-ID', xlabel='Seconds before now')
        self.process_axis.set(title='RAY process CPU', ylabel='CPU [%]', xlabel='Seconds before now', xlim=(-180,0), ylim=(0,110))
        self.memory_axis.set(title='Calculation memory usage', ylabel='RSS [MiB]', xlabel='Seconds before now', xlim=(-180,0), ylim=(0,100))
        self.used_cpu_axis.set(title='Actual used CPUs', ylabel='Logical CPU equivalents', xlabel='Seconds before now', xlim=(-180,0), ylim=(0,1))
        self.used_rays_axis.set(title='Actual rays in use', ylabel='Source rays [million]', xlabel='Seconds before now', xlim=(-180,0), ylim=(0,1))
        self.total_line, = self.process_axis.plot([],[],color=paint.BLUE,linewidth=2.2,label='All RAY processes')
        self.worker_line, = self.process_axis.plot([],[],color=paint.DISABLED,linewidth=1.0,linestyle='--',label='Other scan processes')
        self.ray_memory, = self.memory_axis.plot([],[],color=paint.CYAN,linewidth=1.8,label='All RAY processes')
        self.worker_memory, = self.memory_axis.plot([],[],color=paint.RED,linewidth=1.3,label='Other scan processes')
        self.used_cpu_line, = self.used_cpu_axis.plot([],[],color='#eda72e',linewidth=2.2,label='All scan processes')
        self.total_rays_line, = self.used_rays_axis.plot([],[],color=paint.PURPLE,linewidth=2.2,label='Sum active rays')
        self.mean_rays_line, = self.used_rays_axis.plot([],[],color='#b28ce8',linewidth=1.3,linestyle='--',label='Mean per active client')
        self.core_axis.title.set_fontsize(10)
        self.core_axis.tick_params(labelsize=8)
        for axis in (self.process_axis,self.memory_axis,self.used_cpu_axis,self.used_rays_axis):
            axis.title.set_fontsize(9)
            axis.grid(True,color=paint.GRID,alpha=0.8,linewidth=0.6)
            axis.tick_params(labelsize=8)
        self.canvas = FigureCanvasTkAgg(self.figure,master=self.content)
        height = _workbench_resource_chart_height(0,0,0,self.figure.dpi)
        self.canvas.get_tk_widget().configure(height=height)
        self.canvas.get_tk_widget().pack(fill='x')
        table = ttk.Frame(self.content,style='Card.TFrame',padding=(12,0,12,9))
        self._table_frame=table
        table.pack(fill='x')
        self.tree = ttk.Treeview(table, columns=('pid','cpu','rss','current','allowed','state'), show='headings', height=4)
        for column,label,width in [('pid','Process',235),('cpu','CPU [%]',80),('rss','RSS [MiB]',90),
                                  ('current','Current CPU',90),('allowed','Allowed CPUs',150),('state','Status',110)]:
            self.tree.heading(column,text=label)
            self.tree.column(column,width=width,minwidth=55,stretch=column in ('pid','allowed','state'))
        scroll = ttk.Scrollbar(table,orient='vertical',command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        self.tree.pack(fill='x')
        self.samples = deque(maxlen=256)
        self.last_stamp = None
        self._lines = {}
        self._latest = None
        self._dirty = True
        self._closed=False
        self._viewport_layout_pending=None
        self.scroller.bind('<Configure>',self._viewport_changed,add='+')
        self.content.bind('<Configure>',self._content_changed,add='+')
        top.bind('<Configure>',self._header_changed,add='+')
        table.bind('<Configure>',self._schedule_viewport_layout,add='+')
        self.frame.bind('<Destroy>',self._destroyed,add='+')
        for widget in (self.scroller,self.content,top,self._summary_label,self._note_label,
                       self.canvas.get_tk_widget()):
            widget.bind('<MouseWheel>',self._scroll_viewport,add='+')
            widget.bind('<Button-4>',self._scroll_viewport,add='+')
            widget.bind('<Button-5>',self._scroll_viewport,add='+')
        self.canvas.draw_idle()

    def _scroll_viewport(self,event):
        if self._closed:return
        direction=(-1 if getattr(event,'num',None)==4 else 1 if getattr(event,'num',None)==5
                   else -1 if float(getattr(event,'delta',0))>0 else 1)
        self.scroller.yview_scroll(direction*3,'units')
        return 'break'

    def _show_process_table(self):
        bounds=self.scroller.bbox('all')
        if bounds and bounds[3]>bounds[1]:
            self.scroller.yview_moveto((self._table_frame.winfo_y()-bounds[1])/(bounds[3]-bounds[1]))

    def _schedule_viewport_layout(self,event=None):
        if self._closed:return
        if self._viewport_layout_pending is None:
            self._viewport_layout_pending=self.frame.after_idle(self._layout_viewport)

    def _viewport_changed(self,event):
        if self._closed:return
        self.scroller.itemconfigure(self._content_window,width=max(240,event.width))
        self._schedule_viewport_layout()

    def _header_changed(self,event):
        if self._closed:return
        width=max(200,event.width-24)
        self._note_label.configure(wraplength=width)
        self._schedule_viewport_layout()

    def _content_changed(self,event=None):
        if self._closed:return
        self.scroller.configure(scrollregion=self.scroller.bbox('all'))

    def _layout_viewport(self):
        self._viewport_layout_pending=None
        if self._closed:return
        height=_workbench_resource_chart_height(self.scroller.winfo_height(),
            self._header.winfo_reqheight(),self._table_frame.winfo_reqheight(),self.figure.dpi)
        widget=self.canvas.get_tk_widget()
        if int(float(widget.cget('height')))!=height:widget.configure(height=height)
        self._content_changed()
        self._dirty=True
        if self.frame.winfo_ismapped():self.render()

    def _destroyed(self,event):
        if event.widget is not self.frame:return
        self._closed=True
        pending=self._viewport_layout_pending
        self._viewport_layout_pending=None
        if pending is not None:
            try:self.frame.after_cancel(pending)
            except tk.TclError:pass

    def ingest(self, sample, visible=False):
        if not isinstance(sample,dict):
            return
        self._latest = sample
        if not sample.get('available',False):
            self.summary.set('Resource monitoring is unavailable')
            self.note.set(sample.get('error') or 'For live monitoring: python -m pip install psutil')
            return
        stamp = float(sample.get('timestamp',time.monotonic()))
        if stamp != self.last_stamp:
            self.last_stamp = stamp
            self.samples.append(sample)
            while self.samples and stamp-float(self.samples[0].get('timestamp',stamp)) > self.HISTORY_SECONDS:
                self.samples.popleft()
            self._dirty = True
        if visible:
            self.render()

    def render(self):
        sample = self._latest
        if not sample or not sample.get('available',False) or not self.samples:
            return
        if not self._dirty:
            return
        self._dirty = False
        current = float(sample.get('timestamp',time.monotonic()))
        cpu_ids = list(sample.get('cpu_ids') or sample.get('allowed_cpu_ids') or [])
        heat_times,heat = _workbench_cpu_history_heat(self.samples,cpu_ids,current,self.HISTORY_SECONDS)
        times = []
        totals = []
        workers = []
        memories = []
        worker_memories = []
        used_cpus = []
        total_rays = []
        mean_rays = []
        recent_pids = []
        process_points = {}
        for item in self.samples:
            age = float(item.get('timestamp',current))-current
            times.append(age)
            totals.append(_workbench_finite(item.get('ray_cpu_percent')))
            workers.append(_workbench_finite(item.get('non_ray_cpu_percent',item.get('worker_cpu_percent'))))
            memories.append(_workbench_finite(item.get('ray_rss_mb')))
            worker_memories.append(_workbench_finite(item.get('non_ray_rss_mb',item.get('worker_rss_mb'))))
            cpu_parts=[_workbench_finite(item.get('ray_cpu_percent')),
                       _workbench_finite(item.get('worker_cpu_percent'))]
            cpu_parts=[value for value in cpu_parts if math.isfinite(value)]
            scan_cpu = item.get('scan_cpu_percent',sum(cpu_parts) if cpu_parts else math.nan)
            used_cpus.append(_workbench_finite(scan_cpu)/100.)
            total_rays.append(_workbench_finite(item.get('active_rays_total'))/1.e6)
            mean_rays.append(_workbench_finite(item.get('active_rays_mean'))/1.e6)
            for process in item.get('processes',[]):
                if not process.get('is_ray'):
                    continue
                key = str(process.get('process_key') or process['pid'])
                if key in recent_pids:
                    recent_pids.remove(key)
                recent_pids.append(key)
                xvalues,yvalues = process_points.setdefault(key,([],[]))
                if xvalues and age-xvalues[-1] > 1.75:
                    xvalues.append((age+xvalues[-1])/2)
                    yvalues.append(math.nan)
                xvalues.append(age)
                yvalues.append(_workbench_finite(process.get('cpu_percent')))
        self.core_image.set_data(heat)
        half_step = float(heat_times[1]-heat_times[0])/2
        self.core_image.set_extent((float(heat_times[0])-half_step,float(heat_times[-1])+half_step,
                                    -0.5,max(1,len(cpu_ids))-0.5))
        positions=_workbench_cpu_tick_positions(len(cpu_ids),self.core_axis.get_window_extent().height)
        self.core_axis.set_yticks(positions, [str(cpu_ids[i]) for i in positions])
        self.core_axis.set_ylim(-0.5,max(1,len(cpu_ids))-0.5)
        self.core_axis.set_xlim(-180,0)
        self.total_line.set_data(times,totals)
        self.worker_line.set_data(times,workers)
        self.ray_memory.set_data(times,memories)
        self.worker_memory.set_data(times,worker_memories)
        self.used_cpu_line.set_data(times,used_cpus)
        self.total_rays_line.set_data(times,total_rays)
        self.mean_rays_line.set_data(times,mean_rays)
        current_processes=sorted((row for row in sample.get('processes',[]) if row.get('is_ray')),
            key=lambda row:(_workbench_finite(row.get('cpu_percent'),0.),
                            _workbench_finite(row.get('rss_mb'),0.)),reverse=True)
        current_keys=[str(row.get('process_key') or row['pid']) for row in current_processes]
        shown_pids=list(dict.fromkeys(current_keys+list(reversed(recent_pids))))[:8]
        for pid in list(self._lines):
            if pid not in shown_pids:
                self._lines.pop(pid).remove()
        for pid in shown_pids:
            if pid not in self._lines:
                self._lines[pid], = self.process_axis.plot([],[],linewidth=0.8,alpha=0.65,label=f"PID {str(pid).split(':',1)[0]}")
            self._lines[pid].set_data(*process_points[pid])
        cpu_values = [*totals,*workers,*[value for points in process_points.values() for value in points[1]]]
        maximum = max([100,*[value for value in cpu_values if math.isfinite(value)]])
        memory_maximum = max([100,*[value for value in (*memories,*worker_memories) if math.isfinite(value)]])
        used_cpu_maximum=max([1,*[value for value in used_cpus if math.isfinite(value)]])
        used_rays_maximum=max([1,*[value for value in (*total_rays,*mean_rays) if math.isfinite(value)]])
        self.process_axis.set_ylim(0,maximum*1.15)
        self.memory_axis.set_ylim(0,memory_maximum*1.15)
        self.used_cpu_axis.set_ylim(0,used_cpu_maximum*1.15)
        self.used_rays_axis.set_ylim(0,used_rays_maximum*1.15)
        labelled=[str(row.get('process_key') or row['pid']) for row in current_processes
                  if _workbench_finite(row.get('cpu_percent'),0.)>.1][:3]
        handles=[self.total_line,self.worker_line]+[self._lines[key] for key in labelled if key in self._lines]
        labels=['All RAY processes','Other scan processes']+[
            f'PID {key.split(":",1)[0]}' for key in labelled if key in self._lines]
        legend_axes=getattr(self,'legend_axes',None)
        if legend_axes is not None:
            for axis in (self.process_axis,self.memory_axis,self.used_cpu_axis,self.used_rays_axis):
                legend=axis.get_legend()
                if legend is not None:legend.remove()
            for axis,artists,names in (
                (legend_axes[0],handles,labels),
                (legend_axes[1],[self.ray_memory,self.worker_memory],['All RAY processes','Other scan processes']),
                (legend_axes[2],[self.used_cpu_line],['All scan processes']),
                (legend_axes[3],[self.total_rays_line,self.mean_rays_line],
                 ['Sum active rays','Mean per active client'])):
                axis.clear();axis.set_axis_off()
                width_inches = axis.get_window_extent().width / self.figure.dpi
                columns = max(1,min(3,int(width_inches / 1.35)))
                axis.legend(artists,names,fontsize=6.5,loc='center left',ncol=columns,
                    frameon=False,borderaxespad=0.,columnspacing=.8,handlelength=1.8)
        else:
            self.process_axis.legend(handles,labels,fontsize=6.5,loc='upper left',ncol=2)
        self.tree.delete(*self.tree.get_children())
        for process in sorted(sample.get('processes',[]),key=lambda p:(not p.get('is_ray'),-float(p.get('cpu_percent') or 0))):
            actual_name = str(process.get('name') or '').strip()
            name = ('RAY'+(' · '+actual_name if actual_name else '') if process.get('is_ray') else
                    'Python scan controller' if process.get('is_worker') else actual_name or 'Python')
            current_cpu = process.get('cpu_num')
            self.tree.insert('','end',values=(f"{name} · {process['pid']}",_workbench_metric_text(process.get('cpu_percent')),
                _workbench_metric_text(process.get('rss_mb'),0),'—' if current_cpu is None else str(current_cpu),
                _workbench_cpu_list(process.get('cpu_ids',[])),process.get('status','')))
        self.summary.set(_workbench_resource_summary(sample))
        note = ('One RAY client is one launched RAY process tree; it may be loading, tracing or idle. '
                'Client count, OS-process count, CPU and RSS above share one process sample. '
                'Actual used CPUs includes the scan controller and its descendants, including internal tracer workers. '
                f'100% CPU = one logical processor; {len(cpu_ids)} logical processors available. '
                'Actual rays show the sum and mean source-ray count of active RAY clients; adaptive '
                'pass changes are therefore visible. Core plots show all system activity; gray means no sample.')
        if sample.get('process_sample_incomplete'):
            note += ' Process sampling is incomplete: '+str(sample.get('error') or 'some process counters are unavailable.')
        self.note.set(note)
        self.canvas.draw_idle()


# Native RAY source phase space and its geometric free-space footprint.






class _MisalignmentTab:
    VIEWS = ('Metrics', 'Preview footprint', 'Precise footprint')
    INCIDENT_VIEWS = ('Preview incident', 'Precise incident')
    LABELS = ('Translation X [mm]', 'Translation Y [mm]', 'Translation Z [mm]',
              'Rotation X [mrad]', 'Rotation Y [mrad]', 'Rotation Z [mrad]',
              'Sagittal slope error\nRMS [arcsec]', 'Meridional slope error\nRMS [arcsec]')
    RADIUS_LABELS = ('Sagittal radius [mm]', 'Meridional radius [mm]')
    ICONS = {'mirror': '◒', 'grating': '▤', 'crystal': '◇', 'slit': '║',
             'aperture': '▣', 'imageplane': '◎', 'foil': '▱'}

    def __init__(self, app, page):
        self.app, self.page = app, page
        self.cancel = threading.Event()
        self.document = self.prepared = self.precise_reference = self.precise_result = None
        self.source_launch = None
        self.plane_traces = {}
        self.observations = []
        self.identity = None
        self.job = self.preview_timer = None
        self.selected = None
        self.editors = {}
        self.radius_editors = {}
        self.radius_preview = None
        self.loading = False
        page.columnconfigure(0, weight=3, uniform='misalignment')
        page.columnconfigure(1, weight=7, uniform='misalignment')
        page.rowconfigure(0, weight=1)
        left = ttk.Frame(page, style='Card.TFrame')
        left.grid(row=0, column=0, sticky='nsew', padx=(6, 3), pady=6)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        ttk.Label(left, text='Optical elements', style='Section.TLabel').grid(
            row=0, column=0, sticky='w', padx=6, pady=(4,8))
        listing = _WorkbenchScrollForm(left)
        listing.frame.grid(row=1, column=0, sticky='nsew')
        self.optics = listing.body
        settings = ttk.Frame(left, style='Card.TFrame', padding=6)
        settings.grid(row=2, column=0, sticky='ew')
        self.inspector = app._parameter_panel(settings, 'Element settings', 'settings', scroll=True)
        self.edit_button = app._parameter_panels[-1][0]
        self.edit_button.configure(state='disabled')
        results = ttk.Frame(page, style='Card.TFrame', padding=8)
        results.grid(row=0, column=1, sticky='nsew', padx=(4, 6), pady=6)
        controls = ttk.Frame(results, style='Card.TFrame')
        controls.pack(fill='x', pady=(0, 5))
        controls.columnconfigure(0, weight=1)
        inputs = ttk.Frame(controls, style='Card.TFrame')
        inputs.grid(row=0, column=0, sticky='w')
        observation = ttk.Frame(inputs, style='Card.TFrame')
        observation.pack(side='left', padx=(0, 7))
        ttk.Label(observation, text='Observation plane', style='Card.TLabel').pack(anchor='w')
        self.observation_choice = ttk.Combobox(observation, width=17, state='disabled')
        self.observation_choice.pack(fill='x')
        self.observation_choice.bind('<<ComboboxSelected>>', self.observation_changed)
        _WorkbenchTooltip(self.observation_choice, 'Choose an image plane, aperture or slit from the active RML. At an aperture or slit the plots show the beam through the opening.')
        self.point = [tk.StringVar(master=page) for _ in range(3)]
        for (title, width), variable in zip((('Energy [eV]', 8), ('c', 5), ('Harmonic', 6)), self.point):
            group = ttk.Frame(inputs, style='Card.TFrame')
            group.pack(side='left', padx=(0, 7))
            ttk.Label(group, text=title, style='Card.TLabel').pack(anchor='w')
            entry = ttk.Entry(group, textvariable=variable, width=width, style='Compact.TEntry')
            entry.pack(fill='x')
            entry.bind('<Return>', lambda _: self.prepare())
            variable.trace_add('write', self.point_edited)
        sampling = ttk.Frame(inputs, style='Card.TFrame')
        sampling.pack(side='left', padx=(0, 7))
        ttk.Label(sampling, text='Source rays', style='Card.TLabel').pack(anchor='w')
        self.ray_count = tk.IntVar(master=page, value=131072)
        self.ray_choice = ttk.Combobox(sampling, textvariable=self.ray_count, width=8, state='readonly',
                                      values=(32768, 131072, 262144, 524288, 1048576))
        self.ray_choice.pack(fill='x')
        self.ray_choice.bind('<<ComboboxSelected>>', self.change_sampling)
        _WorkbenchTooltip(self.ray_choice, 'Both methods use the same source sample. More rays give smoother '
                          'profiles at narrow slits and require more memory and time. Changing this prepares a new preview.')
        actions = ttk.Frame(controls, style='Card.TFrame')
        self.trace_button = ttk.Button(actions, text='Precise calc', command=self.trace, style='Run.TButton', padding=(10, 4))
        self.trace_button.pack(side='right', anchor='s')
        self.prepare_button = ttk.Button(actions, text='Prepare preview', command=self.prepare, style='Compact.TButton')
        self.prepare_button.pack(side='right', anchor='s', padx=(0, 5))
        app._result_cache_button(actions, 'misalignment').pack(side='right', anchor='s', padx=(0,5))
        actions.grid(row=0, column=1, sticky='se')

        def reflow_controls(event):
            stacked = event.width < inputs.winfo_reqwidth() + actions.winfo_reqwidth()
            if int(actions.grid_info()['row']) != int(stacked):
                actions.grid_configure(row=int(stacked), column=int(not stacked), pady=(4, 0) if stacked else 0)

        controls.bind('<Configure>', reflow_controls)
        view_row = ttk.Frame(results, style='Card.TFrame')
        view_row.pack(fill='x', pady=(0, 4))
        self.all_quadratic = tk.BooleanVar(master=page, value=True)
        all_optics = ttk.Checkbutton(view_row, text='Quadratic all optics', variable=self.all_quadratic,
                                    command=self.change_preview_model)
        all_optics.pack(side='right', padx=(8, 0))
        _WorkbenchTooltip(all_optics, 'Include second-order transport through all mirrors and gratings. Switching prepares the new model.')
        _WorkbenchTooltip(self.trace_button, 'Run a pair of Internal point traces up to the selected plane, using matched source samples.')
        self.view = tk.StringVar(master=page, value=self.VIEWS[0])
        self.view_choice = ttk.Combobox(view_row, textvariable=self.view, values=self.VIEWS, width=19, state='readonly')
        self.view_choice.pack(side='left', padx=(0, 8))
        self.view_choice.bind('<<ComboboxSelected>>', self.show_view)
        _WorkbenchTooltip(self.view_choice, 'Footprint shows transmitted rays. Incident shows all rays reaching the selected aperture or slit, with the opening outlined.')
        self.width_method = tk.StringVar(master=page, value='Gaussian FWHM')
        method = ttk.Combobox(view_row, textvariable=self.width_method, state='readonly',
                              values=('Gaussian FWHM', 'Histogram FWHM'), width=18)
        method.pack(side='left')
        method.bind('<<ComboboxSelected>>', lambda _: self.queue_preview())
        _WorkbenchTooltip(method, 'Gaussian uses 2.355 × weighted RMS as in 0.704. Histogram uses the connected peak at half height as in Internal Trace point. This changes widths and E/ΔE only. Insufficient samples give no width.')
        self.note = tk.StringVar(master=page)
        notice = ttk.Label(results, textvariable=self.note, style='Muted.TLabel', justify='left')
        notice.pack(fill='x', pady=(0, 4))
        notice.bind('<Configure>', lambda event: notice.configure(wraplength=max(180, event.width-6)))
        self.panel = _WorkbenchPlotPanel(results)
        self.panel.placeholder.configure(text='Select a beamline to prepare its misalignment preview.')
        self.plot = MisalignmentPlot(self.panel, PLOT_THEME)
        self.footprint_panel = _WorkbenchPlotPanel(results)
        self.footprint_panel.frame.pack_forget()
        self.footprint_plot = MisalignmentFootprintPlot(self.footprint_panel, PLOT_THEME)
        self.footprint_plot.clear('Select a beamline to prepare its misalignment preview.')
        self.footprint_controls = ttk.Frame(results, style='Card.TFrame')
        self.footprint_equal_scale = tk.BooleanVar(master=page, value=False)
        self.footprint_show_profiles = tk.BooleanVar(master=page, value=True)
        self.footprint_mode = tk.StringVar(master=page, value=self.footprint_plot.mode)
        self.footprint_grid = tk.StringVar(master=page, value=self.footprint_plot.grid)
        ttk.Label(self.footprint_controls, text='Footprint', style='Card.TLabel').pack(side='left', padx=(0, 5))
        self.footprint_mode_choice = ttk.Combobox(self.footprint_controls, textvariable=self.footprint_mode,
            values=self.footprint_plot.MODES, width=8, state='readonly')
        self.footprint_mode_choice.pack(side='left', padx=(0, 12))
        self.footprint_mode_choice.bind('<<ComboboxSelected>>', self.update_footprint_display)
        self.footprint_scale_check = ttk.Checkbutton(self.footprint_controls, text='Equal X/Y scale',
            variable=self.footprint_equal_scale, command=self.update_footprint_display)
        self.footprint_profiles_check = ttk.Checkbutton(self.footprint_controls, text='X/Y profiles',
            variable=self.footprint_show_profiles, command=self.update_footprint_display)
        self.footprint_scale_check.pack(side='left', padx=(0, 12))
        self.footprint_profiles_check.pack(side='left', padx=(0, 12))
        ttk.Label(self.footprint_controls, text='Density grid', style='Card.TLabel').pack(side='left', padx=(0, 5))
        self.footprint_grid_choice = ttk.Combobox(self.footprint_controls, textvariable=self.footprint_grid,
            values=self.footprint_plot.GRID_LEVELS, width=9, state='readonly')
        self.footprint_grid_choice.pack(side='left')
        self.footprint_grid_choice.bind('<<ComboboxSelected>>', self.update_footprint_display)
        _WorkbenchTooltip(self.footprint_scale_check, 'Show one micrometre at the same scale on X and Y by expanding the visible range inside the fixed plot frames.')
        _WorkbenchTooltip(self.footprint_profiles_check, 'Show the X and Y flux profiles, each integrated over the other coordinate.')
        _WorkbenchTooltip(self.footprint_mode_choice, 'Rays shows each hit at the selected plane, coloured by local flux density. Density shows the same hits in bins.')
        _WorkbenchTooltip(self.footprint_grid_choice, 'Fine is the default and doubles the bin count along each axis. Both settings use the existing hits for colours, readout and profiles.')
        app.plot_panels['misalignment'] = self.panel
        app.plot_panels['misalignment_footprints'] = self.footprint_panel

    def show_view(self, _event=None):
        if self.view.get() == self.VIEWS[0]:
            self.footprint_panel.frame.pack_forget()
            self.footprint_controls.pack_forget()
            self.panel.frame.pack(fill='both', expand=True)
        else:
            self.panel.frame.pack_forget()
            self.footprint_controls.pack(side='top', fill='x', pady=(0, 5))
            self.footprint_panel.frame.pack(side='top', fill='both', expand=True)
        self.queue_preview()

    def update_footprint_display(self, _event=None):
        self.footprint_plot.set_display(equal_scale=self.footprint_equal_scale.get(),
                                        show_profiles=self.footprint_show_profiles.get(),
                                        mode=self.footprint_mode.get(), grid=self.footprint_grid.get())

    def sync_observation_views(self):
        selected = self.observation_choice.current()
        if selected >= 0:
            index = self.observations[selected][0]
            if _heat_kind(self.document['components'][index], index) in misalignment.LIMITING_PLANES:
                self.view_choice.configure(values=(self.VIEWS[0], self.VIEWS[1], self.INCIDENT_VIEWS[0],
                                                   self.VIEWS[2], self.INCIDENT_VIEWS[1]))
                return
        self.view_choice.configure(values=self.VIEWS)
        if self.view.get() in self.INCIDENT_VIEWS:
            self.view.set(self.VIEWS[1+self.INCIDENT_VIEWS.index(self.view.get())])

    def refresh(self, *, auto_prepare=True):
        document = self.app._scan_rml_document()
        identity = (document['rml_sha256'], document['summary']['path']) if document else None
        if document is not None and identity == self.identity:
            if auto_prepare and self.prepared is not None and self.optical_settings() != self.prepared_settings:
                self.point_edited()
                self.prepare()
            return
        self.cancel.set()
        self.job = self.prepared = self.precise_reference = self.precise_result = None
        self.source_launch = None
        self.plane_traces.clear()
        self.radius_preview = None
        self.document = document
        self.identity = identity
        self.selected = None
        self.edit_button.configure(state='disabled')
        self.loading = True
        for parent in (self.optics, self.inspector):
            for child in parent.winfo_children():
                child.destroy()
        self.editors = {}
        self.radius_editors = {}
        self.figures_empty()
        self.observations = _misalignment_observations(document) if document else []
        self.observation_choice.set('')
        self.observation_choice.configure(values=[f'{index} · {name}' for index, name in self.observations],
                                          state='readonly' if self.observations else 'disabled')
        if self.observations:
            self.observation_choice.current(self.observations.index(_misalignment_default_observation(document, self.observations)))
        self.sync_observation_views()
        if not self.observations:
            self.note.set('This RML has no observation planes.' if document else 'Select an RML beamline.')
            self.loading = False
            self.update_buttons()
            return
        self.components = document['components'][1:]
        self.reference = np.array([_misalignment_rml_values(component) for component in self.components])
        self.values = [list(map(lambda x: f'{x:.9g}', row)) for row in self.reference]
        self.radius_reference = {}
        for index, component in enumerate(self.components):
            try:
                radii = _misalignment_radii(component)
            except ValueError:
                continue
            if radii is not None:
                self.radius_reference[index] = radii
        self.radius_values = {index: [self.radius_text(value) for value in radii]
                              for index, radii in self.radius_reference.items()}
        self.optic_choice = tk.IntVar(master=self.page, value=-1)
        first_mirror = None
        for index, component in enumerate(self.components):
            kind = _heat_kind(component, index+1)
            icon = self.ICONS.get(kind, '○')
            label = f"{icon}  {component['name']}…"
            button = ttk.Radiobutton(self.optics, text=label, variable=self.optic_choice,
                value=index, command=lambda i=index:self.edit_element(i), style='Toolbutton')
            button.pack(fill='x', pady=(0, 3))
            _WorkbenchTooltip(button, f"{component['name']} · {component['type']}")
            if kind == 'mirror' and first_mirror is None:
                first_mirror = index
        if self.components:
            self.select(first_mirror if first_mirror is not None else 0)
        try:
            defaults = heatload_operating_defaults(document)
            # Launch at the source's actual RML resonance. A stored grating
            # setting can be out of range for the selected harmonic.
            if defaults.get('harmonic'):
                defaults['energy_eV'] = defaults['reference_source_energy_eV']
            for variable, value in zip(self.point, (defaults['energy_eV'], defaults['c_factor'], defaults['harmonic'])):
                variable.set(f'{value:g}' if value is not None else '')
        except ValueError as error:
            self.note.set(str(error))
            self.loading = False
            self.update_buttons()
            return
        self.loading = False
        if self.app._dcm_scan():
            self.note.set('DCM preview unavailable. Misalignment does not model crystal rocking curves.')
            self.update_buttons()
        elif auto_prepare:
            self.prepare()
        else:
            self.update_buttons()

    def edit_element(self, index):
        self.select(index)
        self.edit_button.invoke()

    def select(self, index):
        self.selected = index
        self.edit_button.configure(state='normal')
        self.inspector._workbench_scroll_form.canvas.yview_moveto(0.)
        self.optic_choice.set(index)
        for child in self.inspector.winfo_children():
            child.destroy()
        self.editors = {}
        self.radius_editors = {}
        component = self.components[index]
        kind = _heat_kind(component, index+1)
        ttk.Label(self.inspector, text=component['name'], style='Section.TLabel', wraplength=340).pack(anchor='w')
        ttk.Label(self.inspector, text=component['type'], style='Muted.TLabel', wraplength=340).pack(anchor='w', pady=(0, 8))
        if kind in ('mirror', 'grating', 'crystal'):
            for axis, meaning in ((1, 'in the local plane of incidence (Y–Z)'),
                                  (0, 'across the local plane of incidence (X–Y)')):
                if index in self.radius_values:
                    self.radius_editor(index, axis, meaning)
                self.editor(axis+6, f'RMS slope error {meaning} in arcseconds. A blank field means zero.')
        ttk.Label(self.inspector, text='Local alignment', style='Section.TLabel').pack(anchor='w', pady=(9, 3))
        planes = ('X in the surface, across the meridional direction', 'Y normal to the surface',
                  'Z in the surface, along the meridional direction') if kind in _HEAT_REFLECTORS else (
                  'X across the opening', 'Y across the opening', 'Z normal to the opening')
        for field in range(6):
            axis = planes[field % 3]
            help_text = (f'Shift along local {axis}. Positive values move the element along the positive RML axis.' if field < 3
                         else f'Right-hand rotation about local {axis}, around the stored element centre.')
            self.editor(field, help_text + ' The preview acts on the difference from the RML value. A blank field means zero.')
        ttk.Button(self.inspector, text='Reset optic', command=self.reset_optic).pack(fill='x', pady=(7, 3))

    def editor(self, field, help_text):
        label = ttk.Label(self.inspector, text=self.LABELS[field], style='Card.TLabel')
        label.pack(fill='x', pady=(3, 0))
        label.bind('<Configure>', lambda event: label.configure(wraplength=event.width), add='+')
        index = self.selected
        variable = tk.StringVar(master=self.page, value=self.values[index][field])
        entry = ttk.Entry(self.inspector, textvariable=variable, style='Compact.TEntry', width=9)
        entry.pack(fill='x')
        self.editors[field] = variable
        row = _layout_parameters(self.components[index]).get(misalignment.FIELDS[field], {})
        attributes = row.get('attributes', {})
        if attributes.get('enabled') == 'F' and row.get('text'):
            stored = ' '.join(filter(None, (row['text'], attributes.get('unit'))))
            help_text += f' Stored inactive RML value {stored}.'
        _parameter_help(entry, help_text, label)
        variable.trace_add('write', lambda *_: self.edited(index, field, variable.get()))

    @staticmethod
    def radius_text(value):
        return '∞' if math.isinf(value) else str(float(value))

    def radius_editor(self, index, axis, meaning):
        label = ttk.Label(self.inspector, text=self.RADIUS_LABELS[axis], style='Card.TLabel')
        label.pack(fill='x', pady=(3, 0))
        label.bind('<Configure>', lambda event: label.configure(wraplength=event.width), add='+')
        variable = tk.StringVar(master=self.page, value=self.radius_values[index][axis])
        entry = ttk.Entry(self.inspector, textvariable=variable, style='Compact.TEntry', width=9)
        entry.pack(fill='x')
        self.radius_editors[axis] = variable
        _parameter_help(entry, f'Local radius at the optical pole {meaning}. The initial value comes from the RML. '
                               'Blank or 0 sets zero pole curvature, equivalent to an infinite radius.', label)

        def changed(*_):
            self.radius_values[index][axis] = variable.get()
            self.queue_preview()

        variable.trace_add('write', changed)

    def reset_optic(self):
        for field, variable in self.editors.items():
            variable.set(f'{self.reference[self.selected, field]:.9g}')
        for axis, variable in self.radius_editors.items():
            variable.set(self.radius_text(self.radius_reference[self.selected][axis]))

    def reset_calculation(self):
        self.cancel.set()
        self.job = self.prepared = self.precise_reference = self.precise_result = None
        self.radius_preview = None
        self.figures_empty()
        self.update_buttons()

    def point_edited(self, *_):
        if self.loading:
            return
        self.source_launch = None
        self.plane_traces.clear()
        self.reset_calculation()
        self.note.set('Prepare preview to use the new operating point.')

    def observation_changed(self, _event=None):
        self.sync_observation_views()
        self.reset_calculation()
        self.prepare()

    def change_sampling(self, _event=None):
        self.point_edited()
        self.prepare()

    def change_preview_model(self):
        self.reset_calculation()
        self.prepare()

    def edited(self, index, field, text):
        self.values[index][field] = text
        self.queue_preview()

    def queue_preview(self):
        if self.preview_timer is None:
            self.preview_timer = self.page.after_idle(self.update_preview)

    def input_changes(self, count=None):
        try:
            values = np.asarray([[float(value.strip().replace(',', '.') or '0') for value in row]
                                 for row in self.values[:count]], float)
        except ValueError as error:
            raise ValueError('Enter valid numbers for alignment and slope errors. A blank field means zero.') from error
        if not np.all(np.isfinite(values)) or np.any(values[:, 6:] < 0.):
            raise ValueError('Enter finite values and nonnegative RMS slopes.')
        return values - self.reference[:count]

    def radius_overrides(self, count):
        def parse(text):
            text = text.strip().replace(',', '.').replace('∞', 'inf')
            value = float(text or '0')
            if math.isnan(value):
                raise ValueError('Invalid radius.')
            return math.inf if value == 0. or math.isinf(value) else value

        overrides = {}
        for index, texts in self.radius_values.items():
            if index >= count:
                continue
            try:
                radii = tuple(map(parse, texts))
            except ValueError as error:
                raise ValueError(f'{self.components[index]["name"]}: enter numeric radii in mm. Blank or 0 gives zero curvature.') from error
            if radii != self.radius_reference[index]:
                overrides[index+1] = radii
        return overrides

    def optical_settings(self):
        config = self.app._raw_config()
        return tuple(config.get(key) for key in ('grating_line_density_l_mm', 'exit_slit_element', 'exit_slit_height_mm',
                                                 'front_width_mm', 'front_height_mm', 'current_mA', 'undulator_sync',
                                                 'undulator_offset_ev'))

    def prepare(self, *, trace_after=False):
        selection = self.observation_choice.current()
        current = self.app._scan_rml_document()
        if not current or self.identity != (current['rml_sha256'], current['summary']['path']):
            self.refresh(auto_prepare=False)
            self.note.set('Beamline changed. Review the new settings before preparing.')
            return
        if self.document is None or self.job is not None or selection < 0 or self.app._dcm_scan():
            return
        try:
            energy, cff, harmonic = [float(v.get().replace(',', '.')) if v.get().strip() else None for v in self.point]
            if energy is None or not math.isfinite(energy) or energy <= 0. or (
                    cff is not None and (not math.isfinite(cff) or cff <= 1.)):
                raise ValueError('Enter positive energy and, for a PGM, c > 1.')
            if source_kind(self.document['source']['type']) == 'undulator':
                if harmonic is None or not math.isfinite(harmonic) or not harmonic.is_integer() or not 1 <= harmonic <= 51:
                    raise ValueError('Enter a harmonic from 1 to 51.')
                harmonic = int(harmonic)
            config = validate_config(self.app._raw_config(), require_files=False)
        except ValueError as error:
            self.note.set(str(error))
            return
        document = self.document
        target, name = self.observations[selection]
        quadratic = 'all' if self.all_quadratic.get() else True
        self.prepared_settings = self.optical_settings()
        samples = self.ray_count.get()
        key = energy, cff, harmonic, samples, self.prepared_settings
        launch = self.source_launch[1] if self.source_launch and self.source_launch[0] == key else None
        if launch is None:
            self.plane_traces.clear()
        self.note.set(f'Preparing preview at {name}…')

        def run(cancel):
            shared_source = launch if launch is not None else _misalignment_launch(document, config, energy, cff, harmonic, samples, cancel)
            prepared = _misalignment_prepare(document, config, energy, cff, harmonic, cancel,
                                             quadratic=quadratic, target=target, launch=shared_source)
            return prepared, shared_source

        def ready(data):
            self.prepared_ready(data, key, target)
            if trace_after:
                self.trace()
        self.background(run, ready)
        self.app._fresh_run_started('misalignment')

    def prepared_ready(self, result, key, target):
        self.prepared, launch = result
        self.source_launch = key, launch
        self.radius_preview = None
        self.precise_reference, self.precise_result = self.plane_traces.get(target, (None, None))
        self.queue_preview()

    def trace(self):
        if 'misalignment' in self.app._fresh_results and self.job is None and not self.app.busy:
            self.prepare(trace_after=True)
            return
        if self.prepared is None or self.job is not None or self.app.busy:
            return
        prepared, reference = self.prepared, self.precise_reference
        count = len(prepared[1])-1
        try:
            changes = self.input_changes(count)
            radii = self.radius_overrides(count)
            _misalignment_surfaces(prepared[1], radii)
        except ValueError as error:
            self.note.set(str(error))
            return

        def run(cancel):
            baseline = reference or _misalignment_precise(prepared, np.zeros_like(changes), cancel, footprint=True)
            point = (_misalignment_precise(prepared, changes, cancel, footprint=True, radii=radii)
                     if radii or np.any(changes) else baseline)
            return baseline, (changes, point, radii)

        target = prepared[1][-1]
        self.background(run, lambda result: self.precise_ready(result, target['index']))
        self.note.set(f"Tracing to {target['name']} with matched source samples…")

    def precise_ready(self, result, target):
        self.plane_traces[target] = result
        self.precise_reference, self.precise_result = result
        self.queue_preview()

    def background(self, calculate, ready):
        self.cancel.set()
        token = self.cancel = threading.Event()
        results = self.job = queue.SimpleQueue()

        def cancel():
            if token.is_set():
                raise CalculationCancelled('Misalignment operating point changed.')

        def work():
            try:
                results.put((True, calculate(cancel)))
            except Exception as error:
                results.put((False, str(error)))

        def poll():
            if self.job is not results:
                return
            try:
                ok, value = results.get_nowait()
            except queue.Empty:
                self.page.after(60, poll)
                return
            self.job = None
            if ok:
                ready(value)
            else:
                self.note.set(value)
            self.update_buttons()

        self.update_buttons()
        threading.Thread(target=work, daemon=True).start()
        self.page.after(60, poll)

    def update_buttons(self):
        self.prepare_button.state(['!disabled' if self.observations and self.job is None and not self.app._dcm_scan() else 'disabled'])
        self.trace_button.state(['!disabled' if self.prepared and self.job is None and not self.app.busy else 'disabled'])
        self.app._sync_result_cache_buttons()

    def figures_empty(self):
        self.plot.clear()
        self.footprint_plot.clear('Prepare the preview to show footprints at the selected plane.')

    def update_preview(self):
        self.preview_timer = None
        if self.prepared is None:
            return
        try:
            model = self.prepared[0]
            changes = self.input_changes(len(model.planes))
            radii = self.radius_overrides(len(model.planes))
            edited = model
            if radii:
                if self.radius_preview is None or self.radius_preview[0] != radii:
                    quadratic = 'all' if self.all_quadratic.get() else True
                    edited = _misalignment_radius_preview(self.prepared, radii, quadratic, lambda: None)
                    self.radius_preview = radii, edited
                else:
                    edited = self.radius_preview[1]
            view = self.view.get()
            preview_footprint = view in (self.VIEWS[1], self.INCIDENT_VIEWS[0])
            result = edited.evaluate(changes, _heat_acceptance, footprint=preview_footprint)
            element = self.prepared[1][-1]
            opening = _misalignment_opening(element) if view != self.VIEWS[0] else ()
        except ValueError as error:
            self.note.set(str(error))
            return
        precise = self.precise_result
        point = precise[1] if precise and np.array_equal(precise[0], changes) and precise[2] == radii else None
        reference, precise_reference = model.reference, self.precise_reference
        if self.width_method.get() == 'Histogram FWHM':
            def display(row):
                return dict(row, **row['histogram']) if row is not None else None
            reference, result, point, precise_reference = map(display, (reference, result, point, precise_reference))
        name = element['name']
        incident = view in self.INCIDENT_VIEWS
        info = f'Preview · {model.description} · flux uses fixed optical transmission.'
        if any(contamination.active(optic.get('contamination')) for optic in self.prepared[1]):
            info += ' Contamination uses the nominal incidence angles.'
        if self.job is not None:
            info += ' · Point trace running.'
        elif point:
            if incident:
                info += f' Traced incident flux {point["incident_footprint"][:, 2].sum():.3g} ph/s.'
            else:
                info += f' Traced flux {point["flux"]:.3g} ph/s.'
        if (radii or np.any(changes)) and math.isfinite(result['center_x']) and math.isfinite(model.reference['center_x']):
            dx = result['center_x'] - model.reference['center_x']
            dy = result['center_y'] - model.reference['center_y']
            info += f' Estimated focus shift {dx:+.2f} µm X, {dy:+.2f} µm Y.'
        if np.max(np.abs(changes[:, :3])) > .25 or np.max(np.abs(changes[:, 3:6])) > .2:
            info += ' Large displacement for the local model. Check with Precise calc.'
        if result['effective'] < (MIN_WIDTH_EFFECTIVE_SAMPLES if self.width_method.get() == 'Histogram FWHM' else 25.):
            info += ' Too little transmitted statistical weight for widths.'
        caption = f'{"incident beam" if incident else "footprint"} at {name}'
        field = 'incident_footprint' if incident else 'footprint'
        if preview_footprint:
            reference = model.reference_incident if incident else model.reference_footprint
            hits = reference, result[field]
            caption = f'Preview · {caption}'
        elif view in (self.VIEWS[2], self.INCIDENT_VIEWS[1]):
            if point is None:
                message = f'Run Precise calc to compare footprints at {name}.'
                self.note.set('Precise trace running…' if self.job is not None else message)
                self.footprint_plot.clear(self.note.get())
                return
            hits = self.precise_reference[field], point[field]
            caption = f'Precise calc · {caption}'
        else:
            self.note.set(info)
            self.plot.update(reference, result, point, precise_reference, observation=name)
            return
        accepted = tuple(_heat_acceptance(element, rays[:, 0], rays[:, 1]) for rays in hits) if incident else None
        # Shapes are normalized to each method's RML reference. Only the full
        # transport evaluates absolute optical losses for the selected geometry.
        if not preview_footprint:
            flux = hits[1][:, 2].sum()
            info = f'Precise · Internal ray trace · {flux:.4g} ph/s'
        else:
            info = 'Preview · relative density · fixed optical transmission'
            if self.job is not None:
                info += ' · trace running'
        counts = f'{len(hits[0]):,} / {len(hits[1]):,} hits (RML / edited)'
        if point and not incident:
            dx = point['spot_x'] - result['spot_x']
            dy = point['spot_y'] - result['spot_y']
            if math.isfinite(dx) and math.isfinite(dy):
                counts += f' · Precise − preview FWHM (X, Y) {dx:+.2f}, {dy:+.2f} µm'
        self.note.set(f'{info} · {counts}')
        self.footprint_plot.update(*hits, caption, opening=opening, accepted=accepted)


class BeamlineWorkbench(WorkspaceNavigation, WorkingPointMixin, _WorkbenchAIMixin):
    """Responsive desktop controller with a private, cancellable scan subprocess."""
    BG, INK = paint.BASE, paint.INK
    HEADER_BG, NAV_BG, NAV_SELECTED = paint.HEADER, paint.HEADER, paint.SELECTED
    EVENT_PREFIX = '@@BEAMLINE_EVENT@@'
    RML_CONTROL_FIELDS = ('grating_line_density_l_mm', 'exit_slit_height_mm')
    SIDEVIEW_SOURCES = ('Current input RML', 'Displayed result RML')
    SIDEVIEW_SCOPES = {'Whole beamline':'full', 'PGM detail':'pgm', 'DCM detail':'dcm', 'Exit-slit detail':'exit'}
    SIDEVIEW_TRACERS = {'Internal':'internal', 'RayUI':'rayui'}
    SIDEVIEW_DISPLAYS = ('RML geometry','Traced rays','Schematic')
    ENERGY_VIEWS = {'2d':'Energy curves','map':'Energy maps'}
    HEAT_VIEWS = {
        'heatload': ('Power maps', 'Set the energy and aperture, then calculate absorbed power. Select an element to inspect its power map.'),
        'cooling': ('Cooling & deformation', 'Calculate absorbed power first. Select an optic, its material and cooling geometry before running the FEM.'),
        'thermal_compare': ('Beam comparison', 'Select the heated optics first. Use Steady comparison for fixed energies or a transient scan for ramps and holds.'),
    }
    TAB_HELP = {
        'bessy': ('Choose a numbered hall section or search for a beamline, branch or RML filename.',
                  'Select a branch and assign an RML. Use beamline opens it in Design. Unlink keeps the file.',
                  'Assignments and catalogue changes are local. Move changes the section for a beamline and its branches.'),
        'dashboard': ('Start with Open RML or select a saved beamline in the header.',
                      'Click an optic in the schematic to see its parameters, or open Side view to inspect the beam path.',
                      'Use Performance to calculate a spectrum, or open Misalignment to estimate the effect of an optic adjustment.'),
        'rml': ('Use New entry to remember a single RML or group several complete RMLs. '
                'Choose a saved beamline and variant to change the active input.',
                'Select an element in the schematic. Edit Key parameters to change the active beamline used by calculations.',
                'Use Detailed to inspect the full RML. Search there, then use Copy row or Ctrl+C.'),
        'sideview': ('Choose RML geometry for metric projections or Schematic for presentation-ready top and side views with a distance ruler.',
                     'Set energy and the number of rays, then use Trace beam. Internal runs without RayUI. Use Tracer to switch engines, or Open trace to inspect a saved snapshot.',
                     'Traced rays uses physical widths by default. Choose Entrance aperture under View to see the opening edges and the transmitted photon fraction from the Internal trace.'),
        'source': ('Start with Detailed (LW). Set the photon energy and, for an undulator, its harmonic. Then select Calculate source.',
                   'Use Gap tuning to set how the undulator follows the monochromator in Internal calculations. Other Source plots use the selected source model.',
                   'Distance applies to spatial plots. Accepted spectrum uses the angular half-width.'),
        'footprint': ('Set E and c, then choose Trace point. When left blank, E and c use the RML reference.',
                      'Internal records every element in one trace. Select Element and Stage to inspect a stored footprint. Compare tracers shows the experiment only.',
                      'Local distances in mm stay linear. Z · colour adjusts the photon flux density scale. On mirrors and gratings local Z is a distance, so the colour control is called Density.',
                      'Equal scales uses the same length per millimetre. Full opening includes the aperture outline. Hold colour scale keeps the density maximum when you switch stages.'),
        '2d': ('Set the energy range and one c value, then use Run energy curve.',
               'For a PGM, c is the cosine of the diffraction angle divided by the cosine of the incidence angle. Start with the RML value. Use Energy maps to compare several c settings.',
               'For ML-PGM, use Trace On Bragg and select Bragg setting c(E) in View to see the settings used.',
               'Trace point uses its own E and c fields. With Internal it records every element. Choose View → Footprint, then select Element and Stage. Switching views uses the recorded data.',
               'Compare tracers compares Internal and RayUI at the experiment. RayUI requires its background executable.',
               'After calculating an Energy map, use Displayed c to view any stored c slice here.'),
        'map': ('Enter the energy range and, for a PGM, the c range. Choose Precision or Survey and select Run scan.',
                'Use MonoDesign guide is available for Internal ML-PGM surveys. It reuses a compatible optical map covering the chosen range.',
                'Choose Transmission vs c in View and select a stored photon energy to see the traces and 50% crossings.',
                'Use Preview workload to check the number of new traces and reusable points before running.',
                'Use Refine map on a completed Internal map to add local traces and compare held-out errors.'),
        'monodesign': ('Choose Grid detail and select Run Design. Plots shows geometry, mirror reflectivity, '
                       'grating efficiency and their combined throughput.',
                       'In Incident beam, the profile energy, c and shared AU1 opening select a saved profile. '
                       'Trace RML profile and update design creates the profile at that setting when needed.',
                       'In PGM, edit dimensions and limits for the design and Side view. Raytracing uses the RML.',
                       'Check Map compares the displayed grating efficiency and M2 reflectivity with direct calculations. '
                       'Refine map adds optical evaluations near steep changes and mechanical limits. '
                       'Run Design, Check Map and Refine map use no raytracing.'),
        'broadband': ('Calculate broadband, then choose an element, stream and diffraction order.',
                      'Harmonic sets the undulator source. Diffraction order selects a branch produced by the grating.',
                      'Sampling sets the number of start rays. Refine reruns the displayed operating point at the next sampling level.',
                      'Choose Photon energy under Footprint colour to colour hits by energy in eV. Select one grating order to inspect its dispersion.',
                      'Open Plot settings above the plots to change the spectrum zoom, footprint area, colour range, or smoothing.',
                      'Hover over the footprint to read its colour value. Export data saves the displayed footprint and spectrum.'),
        'misalignment': ('Set energy and c, then select Prepare preview. Choose an optic and edit its radii, RMS slope errors or local alignment to update the preview.',
                         'An RMS slope error represents variations in the surface tilt. Rotation tilts the entire optic.',
                         'Choose an image plane, aperture or slit under Observation plane. At openings, plots show the transmitted beam in the local coordinates of the selected element.',
                         'For an aperture or slit, select Preview incident or Precise incident to see the opening, clipped rays in magenta and the transmitted share of photon flux.',
                         'Blank optic fields mean zero. A blank or zero radius gives zero curvature at the optical pole. Reset optic restores the RML values.',
                         'Above the footprints, choose Rays for individual hits or Density for the binned map. Fine doubles the bin count per axis using the existing hits.',
                         'Use Equal X/Y scale for a physically scaled view and X/Y profiles for the integrated flux along both axes.',
                         'Use Preview footprint or Precise footprint to compare the beam shape before and after the edit.',
                         'Precise calc compares two Internal traces with matched starting samples. The active RML supplies the reference.'),
        'setup': ('Open the beamline from Home or Beamline. Set the results folder in Files and the grid in Performance.',
                  'Use Advanced for harmonics, sample counts, adaptive sampling and parallel workers. Hover over a field or its label for its definition.'),
        'statistics': ('Select a statistic for the map or open Points to inspect the individual traces.',
                       'Compare weighted effective sample counts and uncertainty when judging small changes.'),
        'history': ('Browse the configured results folder by beamline, calculation or energy.',
                    'Use Load to open one result. Select several with Ctrl or Shift and use Delete to remove them together.'),
        'cpu': ('The graphs and process table update during a calculation. Scroll down to see the individual processes.',
                'A process reading of 100% CPU corresponds to one logical processor.'),
        'log': ('Read the log for calculation stages, warnings and errors.',
                'Use Latest entry to jump to the end or Copy log to put the full text on the clipboard.'),
        'ai_tools': ('In AI Assistant, choose the evidence, preview it, then send a question to the selected provider.',
                     'In Optimizer, set the target and parameter bounds before starting the RayUI run.'),
    }

    def __init__(self, root, initial_config=None, result_path=None):
        global tk, ttk, messagebox
        import tkinter as tk
        from tkinter import messagebox, ttk
        self.root = root
        self.root.title('BEAMLINE Workbench '+APP_VERSION)
        icons = Path(__file__).with_name('assets')
        windows_icon = icons / 'workbench.ico'
        if sys.platform == 'win32' and windows_icon.is_file():
            root.iconbitmap(str(windows_icon))
            root.iconbitmap(default=str(windows_icon))
        elif (icons / 'workbench.png').is_file():
            root.iconphoto(True, tk.PhotoImage(master=root,file=str(icons / 'workbench.png')))
        width = max(900, min(1690, root.winfo_screenwidth() - 70))
        height = max(640, min(1040, root.winfo_screenheight() - 90))
        root.geometry(f'{width}x{height}+25+25')
        root.minsize(min(1180, width), min(740, height))
        root.configure(background=self.BG)
        self.result = None
        self.rml_document = None
        # The read-only RML tab may show a saved result. Scan controls must
        # remain bound to the RML selected in Files, not to that result's file.
        self._input_rml_document = None
        self._pgm_controls = {}
        self._rml_auto_fields = set(self.RML_CONTROL_FIELDS)
        self._pgm_rml_identity = None
        self._slit_choice_values = {}
        self.process = None
        self.busy = self.closing = self.cancel_requested = False
        self.queue = queue.Queue()
        self.variables, self.editors, self.labels, self.browse_buttons = {}, {}, {}, {}
        self.path_hints, self.path_hint_labels = {}, {}
        self.rml_restore_buttons, self.rml_control_hints = {}, {}
        self._field_widgets = {}
        self.config_buttons = []
        self.plot_panels = {}
        self.dirty = dict.fromkeys(('source','2d','map','sideview','heatload','cooling',
                                    'thermal_compare','broadband','statistics'), True)
        self._statistics_table_dirty = True
        self._execution_snapshot = None
        self._last_ray_budget_signature = None
        self.started = None
        self.run_dir = self.cancel_file = None
        self._poll_id = self._slider_job = self._rml_job = self._sideview_job = None
        self._cancel_at = None
        self._settings_job = None
        self._settings_file = _workbench_settings_path()
        # Always open in the white, export-friendly mode. Appearance is
        # session-only and independent of simulation settings and results.
        self.appearance = tk.StringVar(self.root, value='Light')
        paint.set_light(True)
        set_map_palette(MAP_PALETTES[0])
        self._beamline_library_file = self._settings_file.with_name('beamline_library.json')
        try:
            self._beamline_library = load_beamline_library(self._beamline_library_file)
            library_notice = ''
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            self._beamline_library = {}
            library_notice = f'Could not read the saved beamlines: {error}'
        self._beamline_archive = None
        self._beamline_exact_rml = None
        self._beamline_group = tk.StringVar()
        self._beamline_variant = tk.StringVar()
        self._last_activity = None
        self._stage_started = None
        self._stage_name = ''
        self._reset_stage_eta()
        self._last_event_log = None
        self._next_resource_update = 0.0
        self._preview_generation = 0
        self._preview_pending = self._preview_inflight = self._preview_latest_notice = None
        self._preview_last_applied = 0.0
        self._preview_last_sequence = 0
        self._preview_terminal_state = None
        self._displayed_preview_generation = None
        self._closed = False
        self._plot_retry_job = None
        self._performance_resize_jobs = {}
        self._performance_panel_sizes = {}
        self._last_gui_fault = None
        self._monitor = RuntimeMonitor(interval=1.0)
        self._suspend = True
        self.status = tk.StringVar(value='Ready')
        self.elapsed = tk.StringVar(value='Elapsed  —')
        self.remaining = tk.StringVar(value='Remaining  —')
        self.result_caption = tk.StringVar(value='No scan result loaded')
        self.mono_model_caption = tk.StringVar(value='Mono detected: —')
        self.rml_caption = tk.StringVar(value='No beamline loaded')
        self.dirty_caption = tk.StringVar(value='')
        self.mode_hint = tk.StringVar(value='')
        self.work_hint = tk.StringVar(value='Set scan values to estimate the amount of work.')
        self.activity = tk.StringVar(value='No RAY activity yet')
        self.worker_live_counts=tk.StringVar(value='No active scan · runtime worker counts will appear here.')
        self.worker_live_resources=tk.StringVar(value='Observed CPU / available RAM: —')
        self.worker_live_reason=tk.StringVar(value='Auto adjusts during a running batch; input settings are fixed at Run.')
        self.worker_latest_change=tk.StringVar(value='Worker change: none reported yet.')
        self.ray_latest_change=tk.StringVar(value='Ray-budget change: none reported yet.')
        self.sideview_source = tk.StringVar(value='Current input RML')
        self.sideview_scope = tk.StringVar(value='Whole beamline')
        self.sideview_magnify_widths = tk.BooleanVar(value=False)
        self.sideview_show_faint_tails = tk.BooleanVar(value=False)
        self.sideview_beam_mode = tk.StringVar(value='Schematic')
        self.sideview_trace_energy = tk.StringVar(value='500')
        self.sideview_trace_c = tk.StringVar(value='2.25')
        self.sideview_trace_rays = tk.StringVar(value='100000')
        self.sideview_tracer = tk.StringVar(value='RayUI')
        self.sideview_optics_mode = tk.StringVar(value='fast')
        self.sideview_trace_status = tk.StringVar(value='Trace beam shows the weighted divergence, beam widths and path at the selected operating point.')
        self.sideview_schematic_hint = tk.StringVar(value='Export figure saves a 16:9 schematic. Choose PDF or SVG for editable vector graphics.')
        self._sideview_trace_inputs_touched=False
        self._sideview_trace_prefilling=False
        for variable in (self.sideview_trace_energy,self.sideview_trace_c,self.sideview_trace_rays):
            variable.trace_add('write',lambda *_args:self._sideview_trace_input_changed())
        self._sideview_trace_data = None
        for variable in (self.sideview_tracer, self.sideview_optics_mode):
            variable.trace_add('write', self._mark_sideview_changed)
        self._worker_kind = 'scan'
        self.sideview_caption = tk.StringVar(value='Choose a beamline in Files to inspect its geometry.')
        self._sideview_notes = []
        self._style()
        self._build()
        startup_config = initial_config
        startup_notice = ''
        if startup_config is None and self._settings_file.is_file():
            try:
                startup_config = load_config(self._settings_file)
                startup_notice = 'Previous settings restored automatically.'
            except Exception as exc:
                startup_notice = f'Could not restore previous settings: {exc}'
        self._set_config(startup_config or dict(DEFAULT_CONFIG))
        self.sideview_optics_mode.set((startup_config or DEFAULT_CONFIG).get('optics_mode','fast'))
        self._suspend = False
        self._sync_activity()
        self._load_rml(show_error=False)
        self._monitor.start(worker_pid=None,ray_executable=self.variables['ray_executable'].get())
        if startup_notice:
            self._append_log(startup_notice)
        if library_notice:
            self._append_log(library_notice)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<F5>', self._scan_shortcut)
        self.root.bind('<Control-q>', lambda e: self.close())
        self.root.bind('<Escape>', lambda e: (_WorkbenchTooltip.dismiss_active(), self.cancel_calculation() if self.busy else None))
        self._poll_id = self.root.after(100, self._poll)
        if result_path:
            self.root.after_idle(lambda: self.open_result(result_path))

    def _appearance_switch(self, parent):
        switch = ttk.Frame(parent, style='Card.TFrame')
        switch.pack(side='right', padx=10)
        for mode, hint in [('Light', 'Cobalt blue with white plots and exports'),
                           ('Dark', 'Graphite and amber with dark plots and exports')]:
            button = ttk.Radiobutton(switch, text=mode, value=mode, variable=self.appearance,
                                     style='Appearance.TRadiobutton', command=self._change_appearance)
            button.pack(side='left')
            _WorkbenchTooltip(button, hint)

    def _change_appearance(self):
        from beamline_core.ui_controls import open_file_icon, refresh_widgets
        from beamline_core.plot_theme import refresh_figures

        light = self.appearance.get() == 'Light'
        if light == paint.is_light:
            return
        paint.set_light(light)
        self._style(refresh=True)
        if self._mono_design is not None:
            self._mono_design._make_styles()
            self._mono_design._optic_styles()
        refresh_widgets(self.root, _parameter_icon)
        self._workspace_open_icon = open_file_icon(self.root)
        self._workspace_open_rml.configure(image=self._workspace_open_icon)
        self._layout_workspace_nav(refresh_icons=True)
        refresh_figures()

    def _style(self, refresh=False):
        self.BG, self.INK = paint.BASE, paint.INK
        self.HEADER_BG, self.NAV_BG, self.NAV_SELECTED = paint.HEADER, paint.HEADER, paint.SELECTED
        from beamline_core.ui_controls import configure_workbench_fonts, use_workbench_theme

        style = ttk.Style(self.root)
        use_workbench_theme(style, self.root)
        self.font = 'Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans'
        configure_workbench_fonts(self.root, self.font)
        paint.configure_controls(style, self.root)
        style.configure('Card.TFrame', background=paint.PANEL)
        style.configure('Card.TLabel', background=paint.PANEL)
        style.configure('Muted.TLabel', background=paint.PANEL, foreground=paint.MUTED)
        style.configure('InputError.TLabel', background=paint.ERROR, foreground=paint.RED, padding=(7,5))
        style.configure('GeometryWarning.TLabel', background=paint.SELECTED, foreground=paint.BRIGHT)
        style.configure('GeometryWarning.TFrame', background=paint.SELECTED)
        style.configure('GeometryWarning.TButton', background=paint.SELECTED, foreground=paint.BRIGHT,
                        font=(self.font,10,'underline'))
        style.configure('Footer.TLabel', background=self.BG, foreground=paint.MUTED)
        style.configure('HomeHeading.TLabel', foreground=self.INK, font=(self.font,18,'bold'))
        style.configure('Section.TLabel', background=paint.PANEL, foreground=paint.AMBER, font='TkHeadingFont')
        style.configure('TNotebook', background=self.BG, borderwidth=0, tabmargins=(0,3,0,0))
        style.layout('Workspace.TNotebook.Tab', [])
        style.configure('Workspace.TNotebook', background=self.BG, borderwidth=0, tabmargins=0)
        style.configure('Design.Surface.TFrame', background=self.BG)
        style.configure('Design.TPanedwindow', background=self.BG, sashwidth=12)
        style.configure('Design.Card.TFrame', background=paint.PANEL, borderwidth=1,
                        bordercolor=paint.GRID, lightcolor=paint.GRID, darkcolor=paint.GRID,
                        relief='solid', padding=5)
        style.configure('Action.TButton', foreground=paint.BRIGHT)
        style.configure('Nav.TButton', anchor='w', foreground=paint.AMBER)
        style.layout('Appearance.TRadiobutton', style.layout('Toolbutton'))
        style.configure('Appearance.TRadiobutton', background=paint.FIELD, foreground=paint.INK,
                        padding=('7p', '4p'), font='TkHeadingFont', borderwidth=1)
        style.map('Appearance.TRadiobutton', background=[('selected', paint.AMBER), ('active', paint.HOVER)],
                  foreground=[('selected', paint.ON_AMBER)])
        style.layout('HeatView.TRadiobutton',style.layout('Toolbutton'))
        style.configure('HeatView.TRadiobutton',background=paint.FIELD,foreground=self.INK,
                        font='TkHeadingFont',anchor='center',borderwidth=1,relief='flat')
        style.map('HeatView.TRadiobutton', background=[('selected',paint.SELECTED),('active',paint.HOVER)],
                  foreground=[('selected',paint.AMBER)], bordercolor=[('focus',paint.AMBER),('selected',paint.AMBER)])
        style.configure('Thin.Horizontal.TProgressbar', background=paint.AMBER, troughcolor=paint.FIELD,
                        borderwidth=0, thickness=4)
        def set_button_cursor(event):
            widget = event.widget
            disabled = (widget.instate(('disabled',)) if isinstance(widget, ttk.Widget)
                        else str(widget.cget('state')) == 'disabled')
            cursor = 'arrow' if disabled else 'hand2'
            if str(widget.cget('cursor')) != cursor:
                widget.configure(cursor=cursor)

        if not refresh:
            for widget_class in ('TButton','TMenubutton','TRadiobutton','TCheckbutton',
                                 'Button','Menubutton','Radiobutton','Checkbutton'):
                self.root.bind_class(widget_class, '<Enter>', set_button_cursor, add='+')
                self.root.bind_class(widget_class, '<Motion>', set_button_cursor, add='+')
        self._scale_control_styles(round(self.root.winfo_fpixels('1i')) if sys.platform == 'win32' else 144)

    def _scale_control_styles(self, dpi):
        import tkinter.font as tkfont

        style = ttk.Style(self.root)
        self._ui_scale = dpi / 144
        def pixels(*sizes):
            return tuple(max(1, round(size*self._ui_scale)) for size in sizes)
        for name, padding in (
            ('TNotebook.Tab',(8,8)), ('TEntry',(7,6)),
            ('TCombobox',(6,5)), ('Compact.TCombobox',(4,3)), ('Compact.TEntry',(5,3)),
            ('Compact.TButton',(7,4)), ('TCheckbutton',(3,)), ('HeatView.TRadiobutton',(9,7)),
            ('TButton',(10,7)), ('Calc.TButton',(15,11)), ('Run.TButton',(13,6)), ('Primary.TButton',(13,6)),
            ('Nav.TButton',(10,5)), ('Stop.TButton',(7,4)), ('Treeview.Heading',(7,)),
            ('GeometryWarning.TButton',(7,3)),
        ):
            style.configure(name, padding=pixels(*padding))
        style.configure('TCombobox', arrowsize=pixels(13)[0])
        style.configure('TScrollbar', arrowsize=pixels(14)[0])
        style.configure('TScale', sliderlength=pixels(30)[0])
        rows = tkfont.Font(root=self.root,font=style.lookup('Treeview','font')).metrics('linespace')
        style.configure('Treeview', rowheight=max(pixels(25)[0], rows+round(self.root.winfo_fpixels('4p'))))
        if hasattr(self,'_workspace_nav'):
            self.root.after_idle(self._layout_workspace_nav)

    def _build(self):
        self._fresh_results = set()
        self._result_cache_buttons = []
        self._build_workspace_header()
        workspace = ttk.Frame(self.root, style='Design.Surface.TFrame')
        workspace.pack(fill='both', expand=True, padx=12, pady=(5,5))
        self.right_tabs = ttk.Notebook(workspace, style='Workspace.TNotebook')
        self.right_tabs.pack(fill='both', expand=True)
        self.tabs={}
        for key,title in (('dashboard','Home'),('bessy','BESSY II'),('rml','Beamline'),('sideview','Side view'),
                          ('source','Source'),('energy','Performance'),
                          ('monodesign','MonoDesign'),
                          ('heatload','Heatload'),('broadband','Broadband'),('misalignment','Misalignment'),
                          ('setup','Settings'),('statistics','Statistics'),('history','History'),
                          ('cpu','Resources'),('log','Run log')):
            tab=ttk.Frame(self.right_tabs,style='Card.TFrame')
            self.right_tabs.add(tab,text=title)
            self.tabs[key]=tab
        self.right_tabs.bind('<<NotebookTabChanged>>',lambda event:self._tab_changed())
        left=self.tabs['setup']
        heading=ttk.Frame(left,style='Card.TFrame',padding=(16,14,16,8))
        heading.pack(fill='x')
        ttk.Label(heading,text='Files and scan settings',style='Card.TLabel',font=(self.font,15,'bold')).pack(side='left')
        self._appearance_switch(heading)
        ttk.Label(heading, text='Appearance', style='Muted.TLabel').pack(side='right')
        map_control(heading).pack(side='right', padx=8)
        self.scan_engine=tk.StringVar(value=_SCAN_INTERNAL)
        buttons=ttk.Frame(left,style='Card.TFrame',padding=(10,0,10,9));buttons.pack(fill='x')
        for text,action in [('Load settings...',self.load_settings),('Save settings...',self.save_settings),('Restore defaults',self.reset_settings)]:
            button=ttk.Button(buttons,text=text,command=action)
            button.pack(side='left',padx=3);self.config_buttons.append(button)
        ttk.Button(buttons,text='Back to scan',command=self._select_energy_view).pack(side='right',padx=3)
        for variable in (self.work_hint,self.mode_hint,self.dirty_caption):
            context=ttk.Label(left,textvariable=variable,style='Muted.TLabel',padding=(14,2,14,3))
            context.pack(side='bottom',fill='x')
            context.bind('<Configure>',lambda event,label=context:
                         label.configure(wraplength=max(180,event.width-28)))
        notebook=self.setup_notebook=ttk.Notebook(left);notebook.pack(fill='both',expand=True,padx=10)
        notebook.bind('<<NotebookTabChanged>>',lambda event:_WorkbenchTooltip.dismiss_active())
        # Register even hidden operational settings, so older JSON files retain
        # their values when loaded, edited and saved from the simplified UI.
        for spec in PARAMETER_SCHEMA:self._parameter_variable(spec)
        groups,sections=_workbench_parameter_layout(PARAMETER_SCHEMA)
        self.forms={}
        for group,specs in groups.items():
            form=_WorkbenchScrollForm(notebook);self.forms[group]=form;notebook.add(form.frame,text=group)
            # Keep labels readable while entries absorb changes in sidebar
            # width. Large entry requests used to squeeze labels below their
            # wrap width, cutting words instead of wrapping them.
            form.body.columnconfigure(0,weight=0,minsize=144)
            form.body.columnconfigure(1,weight=1,minsize=0)
            for index,spec in enumerate(specs,start=1):
                self._add_field(form.body,index,spec)
            if group=='Advanced':
                for offset,(title,section_specs) in enumerate(sections.items()):
                    section=self._add_parameter_section(form.body,len(specs)+1+offset,title,section_specs)
                    if title=='Survey refinement':
                        self._survey_section=section
        self.scan_sampling=tk.StringVar(value='Standard')
        self.scan_grid_detail = tk.StringVar(value='Fine')
        self._grid_custom_selected = False
        self.scan_selectors=[]
        self.trace_budgets=[]
        self.c_range_rows=[]
        self._c_range_inputs=[tk.StringVar() for _ in range(3)]
        self._c_range_caption=tk.StringVar()
        self._c_range_pending=False
        for variable in self._c_range_inputs:
            variable.trace_add('write',self._c_range_edited)
        self.point_energy=tk.StringVar()
        self.point_c=tk.StringVar()
        self.point_element=tk.StringVar(value='Experiment (default)')
        self._point_elements={}
        self._heat_sampling=tk.StringVar(value='Standard')
        self.point_controls=[]
        self._displayed_scan_path=None
        self.overview_label='Scan overview (live)'
        self.scan_view_fields={self.overview_label:None, **{_workbench_field_label(key):key for key in FIELD_SPECS}}
        self.scan_views={key:tk.StringVar(value=self.overview_label) for key in ('2d','map')}
        self.map_section_energy=tk.StringVar()
        self.map_section_keys={}
        self.map_section_samples={}
        self.plot_scale=tk.StringVar(value='Power (0.5)')
        self.plot_z_scale=self.plot_scale  # Compatibility: legacy Scale controls the value/colour axis.
        self.shared_spot_scale=tk.BooleanVar(value=False)
        self.show_trace_points=tk.BooleanVar(value=True)
        self.plot_x_scale=tk.StringVar(value='linear')
        self.plot_y_scale=tk.StringVar(value='log')
        self.c_index=tk.DoubleVar(value=0)
        self.c_label=tk.StringVar(value='c = —')
        self.scan_view_choices={}
        from .bessy import Hall
        self.bessy = Hall(self)
        self._build_dashboard_tab()
        self._build_source_tab()
        self.scan_buttons = []
        self.scan_cache_buttons = []
        self.energy_grid_entries = []
        self._build_energy_plots_tab()
        self._build_mono_design_tab()
        self._build_statistics_tab()
        for key in ('2d','map','statistics'):
            self.plot_panels[key].frame.bind('<Configure>',
                lambda event,k=key:self._performance_resized(k,event),add='+')
        self._build_rml_tab()
        self._build_sideview_tab()
        self._build_heatload_tab()
        self._build_broadband_tab()
        self._misalignment_tab = _MisalignmentTab(self, self.tabs['misalignment'])
        self._build_history_tab()
        self.resource_pane=_WorkbenchResourcePane(self.tabs['cpu'])
        log_actions=ttk.Frame(self.tabs['log'],style='Card.TFrame',padding=(10,5))
        log_actions.pack(fill='x')
        self._log_follow=tk.BooleanVar(value=True)
        ttk.Checkbutton(log_actions,text='Follow latest',variable=self._log_follow,
                        command=self._follow_log).pack(side='left')
        ttk.Button(log_actions,text='Latest entry',command=lambda:self.log.see('end'),
                   style='Compact.TButton').pack(side='left',padx=6)
        ttk.Button(log_actions,text='Copy log',command=self._copy_log,
                   style='Compact.TButton').pack(side='right')
        self.log=tk.Text(self.tabs['log'],background=paint.BASE,foreground=paint.INK,
                         font=('Consolas' if sys.platform=='win32' else 'DejaVu Sans Mono',10),wrap='word',relief='flat',padx=13,pady=12,state='disabled')
        logbar=ttk.Scrollbar(self.tabs['log'],orient='vertical',command=self.log.yview)
        self.log.configure(yscrollcommand=logbar.set);logbar.pack(side='right',fill='y');self.log.pack(fill='both',expand=True)
        bottom=ttk.Frame(self.root,padding=(15,2,15,10));bottom.pack(side='bottom',fill='x',before=workspace)
        self.stage_overview=ttk.Frame(bottom)
        self.stage_overview.pack(fill='x',pady=(2,7))
        self.stage_counter=tk.StringVar(value='Stages · ready')
        stage_header=ttk.Frame(self.stage_overview)
        stage_header.pack(fill='x')
        ttk.Label(stage_header,textvariable=self.stage_counter,style='Footer.TLabel').pack(side='left')
        self._show_stage_details=True
        self._stage_toggle=ttk.Button(stage_header,text='Hide stages',style='Compact.TButton',
                                     command=self._toggle_stage_details)
        self._stage_toggle.pack(side='right')
        self.stage_table=ttk.Frame(self.stage_overview)
        self.stage_table.pack(fill='x',pady=(3,0))
        self._overview_index=-1
        self._overview_adaptive=True
        self._overview_cells=[]
        self._set_stage_plan(True)
        self.progress=ttk.Progressbar(bottom,maximum=100,mode='determinate',style='Thin.Horizontal.TProgressbar');self.progress.pack(fill='x',pady=(0,7))
        activity_label=tk.Label(bottom,textvariable=self.activity,wraplength=1100,
            background=self.BG,foreground=paint.MUTED,font="TkDefaultFont",anchor='w',justify='left',
            borderwidth=0,highlightthickness=0)
        activity_label.pack(fill='x',pady=(0,3))
        self._workspace_activity_label = activity_label
        activity_label.bind('<Configure>',lambda event:activity_label.configure(wraplength=max(150,event.width)))
        status_row=ttk.Frame(bottom)
        status_row.pack(fill='x')
        self._workspace_status_row = status_row
        status_row.columnconfigure(0,weight=1)
        status_label=tk.Label(status_row,textvariable=self.status,wraplength=850,
            background=self.BG,foreground=self.INK,font=(self.font,10,'bold'),anchor='w',justify='left',
            borderwidth=0,highlightthickness=0)
        status_label.grid(row=0,column=0,sticky='ew')
        status_label.bind('<Configure>',lambda event:status_label.configure(wraplength=max(150,event.width)))
        self._build_workspace_status_controls(status_row)
        ttk.Label(status_row,textvariable=self.elapsed,style='Footer.TLabel').grid(row=0,column=4,padx=(12,0))
        ttk.Label(status_row,textvariable=self.remaining,style='Footer.TLabel').grid(row=0,column=5,padx=(15,0))
        ttk.Button(status_row, text='Help · F1', command=self._show_tab_help,
                   style='Compact.TButton').grid(row=0,column=6,padx=(12,0))
        self._build_ai_tabs()
        self._build_workspace_navigation()
        self.scan_context.listen()
        self.scan_engine.trace_add('write',lambda *_:self._sync_activity())
        self._sync_stage_visibility()

    def _set_stage_plan(self,adaptive,steps=None):
        if not hasattr(self,'stage_table'):return
        self._overview_adaptive=bool(adaptive)
        default_steps=(['Read beamline','Source / scan grid','Initial RAY support','Adaptive refinement',
                        'Independent validation','Finalize results','Experiment footprint','Finalize / save']
                       if adaptive else
                       ['Read beamline','Source / scan grid','Exact RAY scan','Finalize results',
                        'Experiment footprint','Finalize / save'])
        self._overview_steps=tuple(steps or default_steps)
        self._overview_skipped=set()
        names=self._overview_steps
        for child in self.stage_table.winfo_children():child.destroy()
        self._overview_cells=[]
        for column,name in enumerate(names):
            heading=tk.Label(self.stage_table,text=f'Stage {column+1}\n{name}',
                bg=paint.FIELD,fg=self.INK,font="TkDefaultFont",padx=3,pady=4)
            heading.grid(row=0,column=column,sticky='nsew',padx=1)
            cell=tk.Label(self.stage_table,text='Pending',bg=paint.FIELD,fg=paint.MUTED,
                font=(self.font,10,'bold'),pady=4)
            cell.grid(row=1,column=column,sticky='ew',padx=1,pady=(1,0))
            self._overview_cells.append(cell)
        previous_columns=getattr(self,'_overview_column_count',0)
        for column in range(max(previous_columns,len(names))):
            self.stage_table.columnconfigure(column,weight=0,minsize=0,uniform='')
        for column in range(len(names)):
            self.stage_table.columnconfigure(column,weight=1,uniform='stages')
        self._overview_column_count=len(names)
        self._paint_stages()

    def _paint_stages(self,terminal=None):
        if not hasattr(self,'_overview_cells'):return
        index=getattr(self,'_overview_index',-1)
        for number,cell in enumerate(self._overview_cells):
            if number in self._overview_skipped:
                text,color='Skipped',paint.FIELD
            elif terminal=='finished' or number<index:
                text,color='Finished',paint.SUCCESS
            elif number==index:
                text,color=({'cancelled':('Cancelled',paint.SELECTED),'failed':('Failed',paint.ERROR)}.get(
                    terminal,('Running',paint.SELECTED)))
            else:text,color='Pending',paint.FIELD
            cell.configure(text=text,bg=color)
        total=len(self._overview_cells)
        self.stage_counter.set('Stages · finished' if terminal=='finished' else
            f'Stage {index+1} of {total}'+(f' · {terminal}' if terminal else '') if index>=0 else 'Stages · ready')

    def _overview_stage(self,name,skipped=False):
        name=str(name)
        if name in self._overview_steps:
            index=self._overview_steps.index(name)
        else:
            normalized=name.lower()
            labels=[str(step).lower() for step in self._overview_steps]
            if 'read beamline' in normalized:index=next((i for i,s in enumerate(labels) if 'read beamline' in s),-1)
            elif 'source' in normalized or 'build scan grid' in normalized:
                index=next((i for i,s in enumerate(labels) if 'source / scan grid' in s),-1)
            elif 'validation' in normalized:
                index=next((i for i,s in enumerate(labels) if 'validation' in s),-1)
            elif 'adaptive round' in normalized or 'interpolation model' in normalized:
                index=next((i for i,s in enumerate(labels) if 'adaptive refinement' in s),-1)
            elif 'initial ray support' in normalized:
                index=next((i for i,s in enumerate(labels) if 'initial ray support' in s),-1)
            elif 'dcm exact energy scan' in normalized or 'exact energy scan' in normalized:
                index=next((i for i,s in enumerate(labels) if 'exact energy scan' in s or 'exact ray scan' in s),-1)
            elif 'exact scan' in normalized or 'rayui point trace' in normalized:
                index=next((i for i,s in enumerate(labels) if 'exact ray scan' in s or 'rayui point trace' in s),-1)
            elif 'internal spectral trace' in normalized:
                index=next((i for i,s in enumerate(labels) if 'internal spectral trace' in s),-1)
            elif 'rcwa component maps' in normalized:
                index=next((i for i,s in enumerate(labels) if 'rcwa component maps' in s),-1)
            elif 'experiment footprint' in normalized:
                index=next((i for i,s in enumerate(labels) if 'experiment footprint' in s),-1)
            elif 'finalize results' in normalized:
                index=next((i for i,s in enumerate(labels) if 'finalize results' in s),-1)
            elif 'finalize' in normalized or 'save' in normalized:
                index=next((i for i,s in enumerate(labels) if 'finalize / save' in s or s.startswith('finalize')), -1)
            else:return
            if index<0:
                if 'finalize results' in normalized or 'experiment footprint' in normalized or 'finalize' in normalized:
                    index=len(self._overview_cells)-1
                else:return
        if skipped:
            self._overview_skipped.add(index)
        else:
            self._overview_skipped.discard(index)
        self._overview_index=max(self._overview_index,index)
        self._paint_stages()

    def _toggle_stage_details(self):
        self._show_stage_details=not self._show_stage_details
        if self._show_stage_details:
            self.stage_table.pack(fill='x',pady=(3,0))
        else:
            self.stage_table.pack_forget()
        self._stage_toggle.configure(text='Hide stages' if self._show_stage_details else 'Show stages')

    def _sync_stage_visibility(self):
        if not hasattr(self,'stage_overview') or not hasattr(self,'progress'):
            return
        on_scan = self.right_tabs.select()==str(self.tabs['energy'])
        on_comparison = (self.right_tabs.select()==str(self.tabs['heatload'])
                         and self._heat_result_view.get()=='thermal_compare'
                         and self._thermal_result is not None)
        active_scan = self.busy and self._worker_kind == 'scan'
        activity = self._workspace_activity_label
        if self.busy and not self.progress.winfo_manager():
            self.progress.pack(fill='x', pady=(0,4), before=self._workspace_status_row)
        elif not self.busy:
            self.progress.pack_forget()
        if active_scan or (self.busy and (on_scan or on_comparison)):
            if not self.stage_overview.winfo_manager():
                self.stage_overview.pack(fill='x',pady=(2,5),before=self.progress)
        else:
            self.stage_overview.pack_forget()
        quiet = not self.busy
        if quiet:
            activity.pack_forget()
        elif not activity.winfo_manager():
            activity.pack(fill='x', pady=(0,3), before=self._workspace_status_row)

    def _build_workspace_header(self):
        from tkinter import font as tkfont
        from beamline_core.ui_controls import open_file_icon

        header = tk.Frame(self.root, background=self.HEADER_BG, padx=22, pady=10)
        header.pack(fill='x')
        tk.Label(header, text='Beamline Workbench', background=self.HEADER_BG, foreground=paint.INK,
                 font=(self.font,13,'bold')).pack(side='left')
        self.root.bind('<F1>', self._show_tab_help)
        self._workspace_beamline = tk.Label(header, width=30, anchor='e', text='No beamline selected',
            background=self.HEADER_BG, foreground=paint.INK, font=(self.font,13,'bold'))
        self._workspace_beamline.pack(side='right')
        self._appearance_switch(header)
        self._workspace_beamline_tip = _WorkbenchTooltip(self._workspace_beamline, 'Active RML')
        self._workspace_open_icon = open_file_icon(header)
        self._workspace_open_rml = ttk.Button(header, text='Open RML…', image=self._workspace_open_icon,
            compound='left', command=lambda: self._browse('rml_path'), style='Run.TButton')
        def fit_beamline_selector(event):
            # Size the name field for the available header width at this display scale.
            font = tkfont.Font(root=self.root, font=self._workspace_beamline.cget('font'))
            width = max(18, min(36, int(event.width * .44 / max(1, font.measure('0')))))
            if int(self._workspace_beamline.cget('width')) != width:
                self._workspace_beamline.configure(width=width)
        header.bind('<Configure>', fit_beamline_selector, add='+')

    def _build_workspace_status_controls(self, status_row):
        self._workspace_beamline_status = ttk.Label(status_row,style='Footer.TLabel')
        self._workspace_beamline_status.grid(row=0,column=1,padx=(10,0))
        self._workspace_sync_label = tk.StringVar()
        sync_button = self._workspace_sync_button = ttk.Button(
            status_row, textvariable=self._workspace_sync_label, style='Compact.TButton',
            command=self._open_gap_tuning)
        sync_button.grid(row=0,column=2,padx=(12,0))
        sync_button.grid_remove()
        _WorkbenchTooltip(sync_button, 'Show or change the global undulator synchronization in Source → Gap tuning.')

        def update_sync(*_):
            names = {PEAK:'Peak', BLUE_50:'50% blue', CUSTOM:'Custom',
                     ON_AXIS:'On-axis', SLIT_FLUX:'Max flux', BRILLIANCE:'Max brilliance'}
            mode = self.variables['undulator_sync'].get()
            self._workspace_sync_label.set('Gap · ' + names.get(mode, 'On-axis'))
            if hasattr(self, 'source_table'):
                self._source_tuning_changed()
        variable = self._parameter_variable(next(spec for spec in PARAMETER_SCHEMA if spec['key']=='undulator_sync'))
        variable.trace_add('write', update_sync)
        update_sync()

    def _open_gap_tuning(self):
        self.right_tabs.select(self.tabs['source'])
        self.source_model.set('Detailed (LW)')
        self.source_view.set('Gap tuning')
        self._draw_source()

    def _sync_workspace_beamline(self, path, blocked):
        self._workspace_beamline.configure(text=Path(path).name if path else 'No beamline selected')
        self._workspace_beamline_tip.text = str(path) if path else 'Choose a beamline in BESSY II.'
        self._workspace_open_rml.configure(state='disabled' if blocked else 'normal')
        if path:
            self._workspace_open_rml.pack_forget()
        elif not self._workspace_open_rml.winfo_manager():
            self._workspace_open_rml.pack(side='right', padx=(0,10), after=self._workspace_beamline)

    def _show_tab_help(self,_event=None):
        focused = self.root.focus_get()
        focused_tip = getattr(getattr(focused, '_workbench_tooltip', None), 'text', '')
        key=next((key for key,tab in self.tabs.items() if str(tab)==self.right_tabs.select()),'dashboard')
        title=self.right_tabs.tab(self.tabs[key],'text')
        if key=='energy':
            key=self._energy_result_view.get()
            if self.scan_views[key].get() == _FOOTPRINT_VIEW:
                key = 'footprint'
                title = 'Footprints'
            else:
                title=f'{title} · {self.ENERGY_VIEWS[key]}'
        _WorkbenchTooltip.dismiss_active()
        previous=getattr(self,'_tab_help_window',None)
        if previous is not None and previous.winfo_exists():
            previous.destroy()
        window=self._tab_help_window=tk.Toplevel(self.root)
        window.title(f'{title} · Help')
        window.transient(self.root)
        _size_reading_window(window, self.root, 480, 420)
        frame=ttk.Frame(window,style='Card.TFrame',padding=10)
        frame.pack(fill='both',expand=True)
        ttk.Label(frame,text=title,style='Section.TLabel').pack(anchor='w',pady=(0,8))
        close=ttk.Button(frame,text='Close',command=window.destroy,style='Compact.TButton')
        close.pack(side='bottom',anchor='e',pady=(5,0))
        form=_WorkbenchScrollForm(frame,auto_hide_scrollbar=True)
        form.frame.pack(fill='both',expand=True)
        panel=form.body
        tips=[]
        entries = list(self.HEAT_VIEWS.values()) if key=='heatload' else [('',tip) for tip in self.TAB_HELP[key]]
        if _event is not None and focused_tip:
            entries.insert(0, ('Selected control', focused_tip))
        for label,tip in entries:
            if label:
                ttk.Label(panel,text=label,style='Section.TLabel').pack(anchor='w',pady=(0,2))
            text=ttk.Label(panel,text=tip,style='Card.TLabel',wraplength=360,justify='left')
            text.pack(fill='x',pady=(0,8))
            tips.append(text)
        panel.bind('<Configure>', lambda event: [tip.configure(wraplength=max(100,event.width-32)) for tip in tips], add='+')
        window.bind('<Escape>',lambda event:window.destroy())
        close.focus_set()
        return 'break'

    def _build_statistics_tab(self):
        tab=self.tabs['statistics']
        self.statistics_caption=tk.StringVar(value='Run a scan or open a saved scan to inspect calculated points.')
        banner = ttk.Frame(tab, style='Card.TFrame')
        banner.pack(fill='x')
        self._result_cache_button(banner, 'energy').pack(side='right', padx=8)
        note=tk.Label(banner,textvariable=self.statistics_caption,height=2,anchor='w',justify='left',
                      bg=paint.PANEL,fg=paint.MUTED,font="TkDefaultFont",wraplength=900,padx=12,pady=4)
        note.pack(side='left',fill='x',expand=True)
        note.bind('<Configure>',lambda event:note.configure(wraplength=max(150,event.width-24)))
        self.statistics_tabs=ttk.Notebook(tab)
        self.statistics_tabs.pack(fill='both',expand=True,padx=5,pady=(0,4))
        self.statistics_map_tab=ttk.Frame(self.statistics_tabs,style='Card.TFrame')
        self.statistics_points_tab=ttk.Frame(self.statistics_tabs,style='Card.TFrame')
        self.statistics_tabs.add(self.statistics_map_tab,text='Map')
        self.statistics_tabs.add(self.statistics_points_tab,text='Points')
        self.statistics_tabs.bind('<<NotebookTabChanged>>',lambda event:self._statistics_view_changed())
        specs=globals().get('STATISTIC_SPECS',{'actual_number_rays':{'label':'Source samples in result'}})
        self.statistics_metric_keys=list(specs)
        self.statistics_metric=tk.StringVar(value=self.statistics_metric_keys[0])
        self.statistics_metric_labels={key:(value.get('label',key) if isinstance(value,dict) else str(value))
                                       for key,value in specs.items()}
        self.statistics_metric_display=tk.StringVar(value=self.statistics_metric_labels[self.statistics_metric.get()])
        row=ttk.Frame(self.statistics_map_tab,style='Card.TFrame',padding=(10,7));row.pack(fill='x')
        row, axis_row = self._toolbar_groups(row)
        self.statistics_scale_editors=self._build_axis_scale_tools(axis_row,lambda:self.export_figure('statistics'))
        self._sync_statistics_scale_controls()
        caption=ttk.Label(row,text='Statistic',style='Card.TLabel')
        caption.pack(side='left',padx=(0,8))
        choice=ttk.Combobox(row,state='readonly',textvariable=self.statistics_metric_display,
                           values=list(self.statistics_metric_labels.values()),width=25)
        choice.pack(side='left',fill='x',expand=True);choice.bind('<<ComboboxSelected>>',self._statistics_metric_changed)
        _parameter_help(choice,'Select the statistic shown for each directly calculated scan point.',caption)
        self._statistics_ascii = ttk.Button(row,text='Export ASCII…',style='Compact.TButton', state='disabled',
                   command=lambda:self._export_current_plot_data('statistics','beamline_statistics_plot.txt'))
        self._statistics_ascii.pack(side='right',padx=(6,0))
        self.plot_panels['statistics']=_WorkbenchPlotPanel(self.statistics_map_tab)
        tools=ttk.Frame(self.statistics_points_tab,style='Card.TFrame',padding=(10,7));tools.pack(fill='x')
        ttk.Label(tools,text='Final complete pass at each exact point',style='Muted.TLabel').pack(side='left')
        self._statistics_export_button=ttk.Button(tools,text='Export points ASCII…',
            command=self.export_statistics_data,state='disabled')
        self._statistics_export_button.pack(side='right')
        area=ttk.Frame(self.statistics_points_tab,style='Card.TFrame');area.pack(fill='both',expand=True)
        area.rowconfigure(0,weight=1);area.columnconfigure(0,weight=1)
        columns=('energy','c','harmonic','rays','launched','arrivals','transmitted','error','count_error','effective','passes','basis','status')
        self.statistics_tree=ttk.Treeview(area,columns=columns,show='headings',selectmode='browse')
        headings=('Energy [eV]','c','Harmonic','Final rays','Total launched','Sample arrivals','Sample transmitted',
                  'Flux uncertainty [%]','Count proxy [%]','Effective samples','Passes','Statistical basis','Quality / limit')
        widths=(90,65,75,105,115,125,140,145,125,135,65,220,240)
        for key,title,width in zip(columns,headings,widths):
            self.statistics_tree.heading(key,text=title)
            self.statistics_tree.column(key,width=width,minwidth=55,stretch=False,
                                        anchor='w' if key in ('basis','status') else 'e')
        vertical=ttk.Scrollbar(area,orient='vertical',command=self.statistics_tree.yview)
        horizontal=ttk.Scrollbar(area,orient='horizontal',command=self.statistics_tree.xview)
        self.statistics_tree.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
        self.statistics_tree.grid(row=0,column=0,sticky='nsew')
        vertical.grid(row=0,column=1,sticky='ns');horizontal.grid(row=1,column=0,sticky='ew')

    def _statistics_metric_changed(self,_event=None):
        selected=self.statistics_metric_display.get()
        for key,label in self.statistics_metric_labels.items():
            if label==selected:self.statistics_metric.set(key);break
        self.plot_panels['statistics'].reset_view()
        self._sync_statistics_scale_controls()
        self.dirty['statistics']=True
        self._render_current()

    def _statistics_view_changed(self):
        _WorkbenchTooltip.dismiss_active()
        if hasattr(self,'statistics_tree'):self._render_current()

    def _sync_statistics_scale_controls(self):
        if not hasattr(self, 'statistics_scale_editors'):
            return
        curve = _energy_only_result(self.result or {})
        categorical = STATISTIC_SPECS.get(self.statistics_metric.get(), {}).get('categorical')
        self._show_scale_axes(self.statistics_scale_editors, 'X', None if curve else 'Y · c',
                              None if categorical else 'Y' if curve else 'Z · colour')

    def _refresh_statistics_table(self):
        if not getattr(self,'_statistics_table_dirty',True):
            return
        rows=statistics_rows(self.result) if self.result is not None else []
        self._statistics_export_button.configure(state='normal' if rows else 'disabled')
        tree=self.statistics_tree
        old=set(tree.get_children())
        for index,row in enumerate(rows):
            iid=str(index)
            values=_workbench_statistics_cells(row)
            if iid in old:
                tree.item(iid,values=values);old.remove(iid)
            else:tree.insert('','end',iid=iid,values=values)
        if old:tree.delete(*old)
        self._statistics_table_dirty=False

    def export_statistics_data(self):
        if self.result is None:
            messagebox.showinfo('Export statistics','Run a scan or open a saved result first.',parent=self.root)
            return
        rows=statistics_rows(self.result)
        if not rows:
            messagebox.showinfo('Export statistics','This result has no recorded exact-point statistics.',parent=self.root)
            return
        path,profile=self._ask_ascii_export('Export exact-point ray statistics','beamline_ray_statistics.txt')
        if not path:return
        try:
            # Raw error fractions and explicit units survive numeric export.
            fields=list(dict.fromkeys(key for row in rows for key in row))
            if 'harmonic' in fields:
                fields.remove('harmonic')
                if any((row.get('harmonic') or 0)>0 for row in rows):
                    fields.insert(0,'harmonic')
                    for row in rows:
                        if (row.get('harmonic') or 0)<=0:
                            row['harmonic']=None
            with csv_table(path,fields,profile=profile) as write_row:
                for row in rows:
                    write_row(row.get(key) for key in fields)
            self.status.set('Statistics exported: '+Path(path).name)
        except Exception as exc:
            messagebox.showerror('Export statistics',str(exc),parent=self.root)

    @staticmethod
    def _toolbar_groups(toolbar):
        """Keep two related groups together, stacking them when the panel narrows."""
        left, right = (ttk.Frame(toolbar, style='Card.TFrame') for _ in range(2))
        toolbar.columnconfigure(0, weight=1)
        left.grid(row=0, column=0, sticky='ew')
        right.grid(row=0, column=1, sticky='e', padx=(6, 0))
        stacked = False

        def reflow(event=None):
            nonlocal stacked
            width = toolbar.winfo_width()
            if width <= 1:
                return
            # Include internal padding even when the groups occupy separate rows.
            narrow = left.winfo_reqwidth()+right.winfo_reqwidth()+6 > width-2*left.winfo_x()
            if narrow == stacked:
                return
            stacked = narrow
            right.grid_configure(row=int(narrow), column=int(not narrow),
                                 padx=0 if narrow else (6, 0), pady=(4, 0) if narrow else 0)

        for widget in (toolbar, left, right):
            widget.bind('<Configure>', reflow, add='+')
        return left, right

    def _build_input_toggle(self, split, inputs, toolbar):
        toggle = ttk.Button(toolbar, text='Hide inputs', style='Compact.TButton')
        toggle.pack(side='right', padx=(5,0))
        _WorkbenchTooltip(toggle, 'Hide or restore the complete input panel.')
        sash = None

        def shown():
            return str(inputs) in split.panes()

        def set_visible(visible):
            nonlocal sash
            if visible and not shown():
                split.insert(0, inputs, weight=0)
                if sash is not None:
                    split.sashpos(0, min(sash, split.winfo_width() * 45 // 100))
            elif not visible and shown():
                sash = split.sashpos(0)
                split.forget(inputs)
            toggle.configure(text='Hide inputs' if visible else 'Show inputs')

        toggle.configure(command=lambda: set_visible(not shown()))
        return toggle, set_visible

    def _result_cache_button(self, parent, scope):
        button = ttk.Button(parent, text='Clear cache', style='Compact.TButton',
                            command=lambda: self._clear_result_cache(scope))
        self._result_cache_buttons.append((scope, button))
        _WorkbenchTooltip(button, 'Calculate the next run in this view from scratch. Saved results and exports stay available.')
        return button

    def _clear_result_cache(self, scope):
        if self.busy or self._cooling_running or getattr(getattr(self, '_misalignment_tab', None), 'job', None) is not None:
            self.status.set('Wait for the current calculation to finish before clearing its cache.')
            return
        if scope == 'source':
            self._source_cache.clear()
            getattr(self, '_gap_exit_results', {}).clear()
            self._cancel_gap_exit_flux()
            self._gap_plot_data = None
        elif scope == 'misalignment':
            tab = self._misalignment_tab
            tab.source_launch = None
            tab.plane_traces.clear()
            tab.precise_reference = None
            tab.note.set('Cache cleared. Select Prepare preview to rebuild the reference from the RML.')
        self._fresh_results.add(scope)
        self._sync_result_cache_buttons()
        if scope == 'cooling':
            self._sync_heatload_controls()
            self.status.set('The next FEM run will recalculate absorbed power first.')
        else:
            self.status.set('Next calculation will run without its saved cache.')

    def _sync_result_cache_buttons(self):
        blocked = self.busy or self._cooling_running or getattr(getattr(self, '_misalignment_tab', None), 'job', None) is not None
        for scope, button in self._result_cache_buttons:
            button.configure(text='Fresh run' if scope in self._fresh_results else 'Clear cache',
                             state='disabled' if blocked else 'normal')

    def _fresh_run_started(self, scope):
        self._fresh_results.discard(scope)
        self._sync_result_cache_buttons()

    def _position_control_sash(self, split):
        def place(event):
            if event.width > 600:
                split.sashpos(0, min(int(self.root.winfo_fpixels('1i')*2.7), event.width//3))
                split.unbind('<Configure>', binding)

        binding = split.bind('<Configure>', place, add='+')

    def _build_energy_plots_tab(self):
        tab = self.tabs['energy']
        self._energy_result_view = tk.StringVar(value='2d')
        split = ttk.Panedwindow(tab, orient='horizontal', style='Design.TPanedwindow')
        split.pack(fill='both', expand=True, padx=10, pady=(6,8))
        inputs = ttk.Frame(split, style='Design.Card.TFrame')
        viewport = _WorkbenchScrollForm(split, auto_hide_scrollbar=True)
        # Before the first visit Tk otherwise uses the content's requested
        # width. Rewrapping the working-point notice on an RML edit can then
        # resize its own parent indefinitely. Configure supplies the real width.
        viewport.canvas.itemconfigure(viewport.window_id, width=1)
        plots = viewport.body
        plots.configure(padding=0)
        split.add(inputs, weight=0)
        split.add(viewport.frame, weight=1)

        self._position_control_sash(split)
        self._build_scan_actions(inputs, plots, split)
        self.scan_context = ScanContext(self, plots)

        row = ttk.Frame(plots, style='Card.TFrame', padding=(12,4,12,4))
        row.pack(fill='x')
        self._axis_options = ttk.Frame(plots, style='Card.TFrame', padding=(12,3,12,3))
        self._axis_options_open = False
        options = self._axis_button = ttk.Button(row, text='Plot controls…', style='Compact.TButton')
        options.pack(side='right')
        options.configure(command=self._toggle_axis_options)
        self._show_absorption_edges = tk.BooleanVar(value=False)
        self._hidden_absorption_edges = set()
        edges = self._energy_edges_button = ttk.Menubutton(row,text='Absorption edges',style='Compact.TMenubutton')
        self._energy_edge_menu = tk.Menu(edges,tearoff=False,postcommand=self._populate_energy_edge_menu)
        edges.configure(menu=self._energy_edge_menu)
        edges.pack(side='right',padx=(0,6))
        _WorkbenchTooltip(edges,'Show atomic absorption edges from the coatings and substrates used in this scan. '
                               'Select individual edges by element. Energies are XrayDB references.')
        self._energy_axis_editors = self._build_axis_scale_tools(
            self._axis_options, lambda: self.export_figure(self._energy_result_view.get()), spot_control=True)
        slot = self._energy_view_slot = ttk.Frame(row,style='Card.TFrame')
        slot.pack(side='left',fill='x',expand=True)
        self._energy_view_controls = {key:ttk.Frame(slot,style='Card.TFrame') for key in self.ENERGY_VIEWS}
        for key,controls in self._energy_view_controls.items():
            self._build_scan_view_selector(controls,key)

        self._energy_panels = {key:ttk.Frame(plots,style='Card.TFrame') for key in self.ENERGY_VIEWS}
        curves = self._energy_panels['2d']
        maps = self._energy_panels['map']
        self._curve_header = ttk.Frame(curves,style='Card.TFrame')
        self._curve_header.pack(fill='x')
        self._build_c_controls(self._curve_header)
        self.section_caption=tk.StringVar(value='Choose a calculated c row. Moving the slider does not run new traces.')
        section_label=ttk.Label(self._curve_header,textvariable=self.section_caption,style='Muted.TLabel',padding=(12,0,12,5))
        section_label.pack(fill='x')
        section_label.bind('<Configure>',lambda event:section_label.configure(wraplength=max(150,event.width-24)))
        self.map_section_row=ttk.Frame(maps,style='Card.TFrame',padding=(12,3,12,5))
        energy_label=ttk.Label(self.map_section_row,text='Energy [eV]',style='Card.TLabel')
        energy_label.pack(side='left',padx=(0,8))
        self.map_section_choice=ttk.Combobox(self.map_section_row,state='readonly',
                                            textvariable=self.map_section_energy,width=20)
        self.map_section_choice.pack(side='left')
        _parameter_help(self.map_section_choice,
            'Select a photon energy with a stored c cross-section. X shows c and Y shows transmission.',
            energy_label)
        self.map_section_choice.bind('<<ComboboxSelected>>',lambda _event:self._scan_view_changed('map'))
        self.scan_waiting=False
        self.scan_wait_text=tk.StringVar()
        self.scan_wait_labels={}
        for key,panel in self._energy_panels.items():
            self.plot_panels[key]=_WorkbenchPlotPanel(panel, toolbar_palette=False)
            self.scan_wait_labels[key]=ttk.Label(panel,anchor='center',justify='center',
                style='Muted.TLabel',textvariable=self.scan_wait_text)

        # A wrapped toolbar must not consume the canvas on short, high-DPI
        # displays. Keep a usable plot and scroll the pane only when necessary.
        def reserve_plot(event=None):
            active = self._energy_panels[self._energy_result_view.get()]
            controls = [w for w in plots.pack_slaves() if w not in self._energy_panels.values()]
            controls += [w for w in active.pack_slaves() if w in (self._curve_header, self.map_section_row)]
            view = self.scan_views[self._energy_result_view.get()].get()
            minimum = '3.2i'
            if self.result is not None:
                if view == self.overview_label:
                    minimum = '6.5i'
                elif view == _FOOTPRINT_VIEW:
                    minimum = '4.3i'
            height = sum(w.winfo_reqheight() for w in controls) + plots.winfo_pixels(minimum)
            viewport.canvas.itemconfigure(viewport.window_id, height=max(viewport.canvas.winfo_height(), height))

        self._reserve_energy_plot = reserve_plot
        for widget in (viewport.canvas, *plots.winfo_children(), self._curve_header, self.map_section_row):
            widget.bind('<Configure>', reserve_plot, add='+')
            widget.bind('<Unmap>', reserve_plot, add='+')
        self._show_energy_view()

    def _energy_edge_options(self):
        if self.result is None:
            return ()
        return scan_absorption_edges(self.result,self._scan_rml_document())

    def _visible_energy_edges(self):
        if not self._show_absorption_edges.get():
            return ()
        return tuple(edge for edge in self._energy_edge_options() if edge.key not in self._hidden_absorption_edges)

    def _populate_energy_edge_menu(self):
        menu = self._energy_edge_menu
        menu.delete(0,'end')
        for child in menu.winfo_children():
            child.destroy()
        self._energy_edge_menu_variables = []
        options = self._energy_edge_options()
        menu.add_checkbutton(label='Show absorption edges',variable=self._show_absorption_edges,
                             command=self._energy_edges_changed,state='normal' if options else 'disabled')
        if not options:
            menu.add_command(label='No reference edges available for this scan' if self.result is not None
                             else 'Run or open an energy scan',state='disabled')
            return
        menu.add_separator()
        menu.add_command(label='Select all edges',command=lambda:self._select_all_energy_edges(options,True))
        menu.add_command(label='Clear edge selection',command=lambda:self._select_all_energy_edges(options,False))
        by_element = {}
        for edge in options:
            by_element.setdefault(edge.element,[]).append(edge)
        for element, element_edges in sorted(by_element.items()):
            levels = tk.Menu(menu,tearoff=False)
            menu.add_cascade(label=f'{element} · {", ".join(element_edges[0].materials)}',menu=levels)
            for edge in element_edges:
                checked = tk.BooleanVar(value=edge.key not in self._hidden_absorption_edges)
                self._energy_edge_menu_variables.append(checked)
                levels.add_checkbutton(label=f'{edge.orbital} ({edge.shell}) · {edge.energy_ev:g} eV',variable=checked,
                                       command=lambda key=edge.key,var=checked:self._select_energy_edge(key,var.get()))

    def _select_all_energy_edges(self, options, selected):
        self._hidden_absorption_edges = set() if selected else {edge.key for edge in options}
        if selected:
            self._show_absorption_edges.set(True)
        self._energy_edges_changed()

    def _select_energy_edge(self, key, selected):
        if selected:
            self._hidden_absorption_edges.discard(key)
            self._show_absorption_edges.set(True)
        else:
            self._hidden_absorption_edges.add(key)
        self._energy_edges_changed()

    def _energy_edges_changed(self):
        edges = self._visible_energy_edges()
        for key in self.ENERGY_VIEWS:
            panel = self.plot_panels[key]
            if panel.figure is not None and not self.dirty.get(key):
                show_edge_guides(panel.figure,edges)
                panel.canvas.draw_idle()

    def _select_energy_view(self,key=None):
        if key is not None and key!=self._energy_result_view.get():
            self._energy_result_view.set(key)
            self._show_energy_view()
        self.right_tabs.select(self.tabs['energy'])

    def _build_mono_design_tab(self):
        tab = self.tabs['monodesign']
        self._mono_design = None
        self._mono_design_view = tk.StringVar(value='pgm')
        self._mono_design_pages = {
            'pgm': ttk.Frame(tab, style='Design.Surface.TFrame'),
            'dcm': ttk.Frame(tab, style='Card.TFrame', padding=18),
        }
        dcm = self._mono_design_pages['dcm']
        ttk.Label(dcm, text='DCM design is not available yet.', style='Muted.TLabel').pack(anchor='w')
        ttk.Button(dcm, text='Open PGM design', command=lambda: self._show_mono_design_kind('pgm')).pack(
            anchor='w', pady=(8,0))

    def _show_mono_design_kind(self, kind):
        self._mono_design_view.set(kind)
        self._select_mono_design(self._mono_design_view)

    def _select_mono_design(self, variable):
        key = variable.get()
        for name, page in self._mono_design_pages.items():
            if name != key:
                page.pack_forget()
        page = self._mono_design_pages[key]
        if not page.winfo_manager():
            page.pack(fill='both',expand=True)
        if key == 'pgm' and self._mono_design is None:
            from beamline_core.mono_design_gui import SX700App
            output = Path(self.variables['output_dir'].get()).expanduser() / 'monodesign'
            self._mono_design = SX700App(page,output,energy_map=self._mono_design_energy_map,
                beam_profile_request=self._mono_design_profile_request,worker_script=WORKBENCH_ENTRY,workbench=self,
                aperture_inputs=tuple(self.variables[key] for key in ('front_width_mm','front_height_mm')))
        if key == 'pgm':
            self._sync_mono_design()

    def _sync_mono_design(self):
        design = getattr(self,'_mono_design',None)
        if design is None:
            return
        document = self._scan_rml_document()
        raw = self._raw_config()
        key = (self._mono_mechanics_key(document), (document or {}).get('rml_sha256'),
               raw.get('grating_line_density_l_mm'))
        if key != getattr(self,'_mono_design_optics_key',None):
            try:
                context = self._mono_design_inputs()
            except ValueError as error:
                design.sync_rml(None,str(error))
                self._mono_design_optics_key = None
            else:
                design.sync_rml(context['parameters'],context['caption'],
                                context['models']['unavailable'].values(),context['rml']['rml_sha256'],
                                context['mechanics_key'])
                self._mono_design_optics_key = key
                self.sync_design_point()
        default = _front_aperture(document) if document else None
        try:
            opening = _front_aperture_controls(document,raw) if default else None
        except ValueError:
            opening = None
        design.sync_incident_aperture(default,opening,editable=not self.busy and not self._cooling_running)
        design._sync_states()

    @staticmethod
    def _mono_mechanics_key(document):
        if document:
            summary = document['summary']
            return rml_path_key(summary.get('original_path') or summary['path'])

    def _mono_design_inputs(self):
        document = self._scan_rml_document()
        if document is None:
            raise ValueError('Choose a fixed-exit PGM beamline to start.')
        raw = self._raw_config()
        # Resolve the shared optics without waiting for unrelated next-scan fields.
        options = {key:raw.get(key) for key in ('grating_line_density_l_mm','exit_slit_element')}
        controls = _internal_scan_controls(document,options)
        parameters,caption,models = _mono_design_rml_optics(document,controls)
        components = {component['name']:component for component in document['components']}
        mirror = _layout_parameters(components[models['mirror_name']])
        grating = _layout_parameters(components[models['grating_name']])
        shift = _layout_scalar(mirror,'premirrorShiftZ',length=True)
        offset = _layout_scalar(grating,'pimpaleY0',length=True)
        if (shift is not None and math.isfinite(shift) and shift < 0.
                and _layout_scalar(mirror,'nextElementPositioning',0.) == 0.):
            parameters['optic_dx_mm'] = -shift
        if offset is not None and math.isfinite(offset) and offset != 0.:
            parameters['beam_offset_mm'] = abs(offset)
        return dict(parameters=parameters,caption=caption,models=models,
                    mechanics_key=self._mono_mechanics_key(document),
                    rml=dict(path=document['summary']['path'], filename=document['summary']['filename'],
                             rml_sha256=document['rml_sha256']))

    def _mono_design_started(self, process, cancel_file):
        self.process = process
        self.cancel_file = cancel_file
        self._worker_kind = 'monodesign'
        self.busy = True
        self.cancel_requested = False
        self._cancel_at = None
        self._execution_snapshot = None
        self._point_eta_deadline = None
        self.started = self._stage_started = self._last_activity = time.monotonic()
        self._stage_name = 'MonoDesign PGM'
        self._reset_stage_eta()
        self.elapsed.set('Elapsed  0 s')
        self.remaining.set('Remaining  —')
        self.progress['value'] = 0
        self.status.set('MonoDesign · Starting worker')
        self._monitor.set_worker_pid(process.pid)
        self._sync_activity()

    def _mono_design_stage(self, name, detail):
        now = time.monotonic()
        self._last_activity = now
        if self._stage_name != name:
            self._stage_name = name
            self._stage_started = now
            self.progress['value'] = 0
            self.remaining.set('Remaining  —')
        if not self.cancel_requested:
            self.status.set(f'MonoDesign · {name}' + (f' · {detail}' if detail else ''))
        self._event_log(f'MonoDesign · {name}' + (f' · {detail}' if detail else ''))

    def _mono_design_finished(self, message, *, complete=False):
        self.busy = False
        self.process = None
        self._worker_kind = 'scan'
        self._monitor.set_worker_pid(None)
        self.elapsed.set('Elapsed  '+self._duration(time.monotonic()-self.started))
        self.remaining.set('Remaining  —')
        self.progress['value'] = 100 if complete else 0
        self.activity.set('MonoDesign worker finished')
        self.status.set('MonoDesign · '+message)
        self._sync_activity()

    def _mono_design_profile_request(self):
        document = self._scan_rml_document()
        if document is None:
            raise ValueError('Load the RML whose incoming beam should be used.')
        config = validate_config(dict(self._raw_config(),rml_path=document['summary']['path']),require_files=False)
        controls = _internal_scan_controls(document,config)
        models = _pgm_component_models(document,controls)
        if models is None or models['mirror_name'] is None:
            raise ValueError('The RML needs a fixed-exit PGM with a premirror.')
        if self.common_point and self._mono_design is not None and source_kind(document['source']['type']) == 'undulator':
            energy = float(self._mono_design.variables['example_energy_eV'].get())
            config = self.transfer_point(config, energy)
        return dict(config=config,rml_sha256=document['rml_sha256'],premirror=models['mirror_name'],
                    aperture=_front_aperture_controls(document,config),default_aperture=_front_aperture(document))

    def _mono_design_worker_config(self, context):
        return validate_config(dict(self._raw_config(),rml_path=context['rml']['path']),require_files=False)

    def _open_mono_design_grid_settings(self):
        self._select_energy_view('map')
        self._set_scan_inputs_visible(True)

    def _mono_design_scan_grid(self):
        raw = self._raw_config()
        settings = {key:raw[key] for key in ('energy_min_ev','energy_max_ev','energy_step_ev','c_values')}
        if self._c_range_pending:
            settings['c_values'] = [1.5]
        pending = tuple(var.get() for var in self._c_range_inputs) if self._c_range_pending else None
        key = (tuple(map(str,settings.values())),pending)
        cached = getattr(self,'_mono_design_scan_grid_cache',None)
        if cached is not None and key == cached[0]:
            return cached[1]
        config = validate_config(self._checked_scan_grid(settings))
        cs = cff_grid(values=self._pending_c_factors(config) if pending else config['c_values'])
        energies = make_energy_grid(config['energy_min_ev'],config['energy_max_ev'],config['energy_step_ev'])
        if energies.size < 2 or cs.size < 2:
            raise ValueError('The PGM map needs at least two energies and two c values.')
        self._mono_design_scan_grid_cache = key,(energies,cs)
        return energies,cs

    def _mono_design_adaptive_step(self):
        preset = _SCAN_GRID_PRESETS.get(self.scan_grid_detail.get())
        return preset[3] if preset else None

    def _mono_design_is_multilayer(self):
        document = self._scan_rml_document()
        return bool(document and _heat_ml_pair(document))

    def _mono_design_bragg_rows(self, energies, c_values, step):
        document = self._scan_rml_document()
        if not document or not _heat_ml_pair(document):
            return np.array([])
        raw = self._raw_config()
        controls = _internal_scan_controls(document,{'grating_line_density_l_mm':raw['grating_line_density_l_mm']})
        guide = _heat_ml_bragg_track(document,energies,controls)
        if not guide:
            return np.array([])
        centres = [value for value in guide['c'] if value is not None]
        if not centres:
            return np.array([])
        span = _SCAN_GRID_PRESETS[self.scan_grid_detail.get()][2]
        lower = math.ceil(max(c_values[0],min(centres)-span)/step)
        upper = math.floor(min(c_values[-1],max(centres)+span)/step)
        return step*np.arange(lower,upper+1,dtype=float)

    def _mono_design_output(self):
        return Path(self.variables['output_dir'].get()).expanduser() / 'monodesign'

    def _choose_mono_design_result(self):
        output = self._mono_design_output()
        directory = output if output.is_dir() else output.parent
        path = ask_open_file(parent=self.root,title='Open MonoDesign result',
                             initialdir=str(directory),filetypes=[('MonoDesign result','result.json'),('JSON','*.json')])
        return Path(path).parent if path else None

    def _restore_mono_design_rml(self, summary, folder):
        rml = summary.get('rml') or summary.get('energy_map') or summary.get('incident_profile')
        if not rml or not rml.get('rml_sha256'):
            return True
        document = self._scan_rml_document()
        if document and document['rml_sha256'] == rml['rml_sha256']:
            return True
        metadata = dict(rml_sha256=rml['rml_sha256'],rml_path=rml.get('path'),
                        rml_name=rml.get('filename',rml.get('rml')),rml_snapshot=summary.get('rml_snapshot'))
        return self._restore_saved_result_rml(metadata,Path(folder)/'result.json')

    def _mono_design_adaptive_map(self):
        if self.result is None or len(self.result.get('refined_c',())) <= len(self.result['c_values']):
            return None
        try:
            bundle,_,_ = self._mono_design_energy_map(require_optics=False)
        except ValueError:
            return None
        return bundle

    def _mono_design_energy_map(self, *, require_optics=True):
        bundle = self.result
        if not _completed_pgm_map(bundle):
            raise ValueError('Open or complete a PGM Energy Map first.')
        document = self._scan_rml_document()
        saved = bundle['metadata'].get('beamline') or {}
        if (document is None or document['rml_sha256'] != saved.get('rml_sha256')):
            raise ValueError('Open the saved Energy Map with its associated RML.')
        models = _pgm_component_models(document,bundle['metadata'].get('effective_controls',{}))
        if models is None or not models['mirror_name']:
            raise ValueError('This Energy Map does not identify a fixed-exit PGM and its grating.')
        active = self._mono_design_inputs()['parameters']
        if (not math.isclose(active['groove_density_l_mm'],models['density'],rel_tol=1e-10)
                or active['diffraction_order'] != models['order']):
            raise ValueError('The Energy Map uses a different line density or diffraction order.')
        if require_optics:
            fields = bundle.get('fields',{})
            if not all(name in fields and np.any(np.isfinite(fields[name])) for name in DERIVED_MAP_FIELDS):
                raise ValueError('The selected map needs saved grating-efficiency and premirror-reflectivity data.')
        return bundle,models['density'],models['order']

    def _show_energy_view(self):
        self._sync_workspace_nav()
        key = self._energy_result_view.get()
        for section in (self._energy_panels,self._energy_view_controls):
            for other,widget in section.items():
                if key!=other:
                    widget.pack_forget()
        self._energy_view_controls[key].pack(fill='x')
        self._energy_panels[key].pack(fill='both',expand=True)
        self._sync_footprint_controls()
        self._sync_energy_scan_inputs()
        self._sync_grid_detail()
        self._sync_map_refinement()
        _WorkbenchTooltip.dismiss_active()
        if self.right_tabs.select()==str(self.tabs['energy']):
            self._render_current()

    def _build_scan_view_selector(self,row,key):
        view_label=ttk.Label(row,text='View',style='Card.TLabel')
        view_label.grid(row=0,column=0,padx=(0,6))
        row.columnconfigure(1,weight=1)
        view_fields=[label for label,field in self.scan_view_fields.items()
                     if key!='2d' or field not in DERIVED_MAP_FIELDS]
        choice=ttk.Combobox(row,state='readonly',textvariable=self.scan_views[key],
                            values=(*view_fields,*([_FOOTPRINT_VIEW] if key=='2d' else [])),width=25)
        choice.grid(row=0,column=1,sticky='ew',padx=(0,6))
        if key == '2d':
            self._build_footprint_controls(row)
        self.scan_view_choices[key] = choice, tuple(choice['values'])
        help_text=('Switch between the live overview, an individual curve and the saved footprint.'
                   if key=='2d' else
                   'Switch between performance maps and Transmission vs c at a selected energy. RCWA component maps are also available for ML-PGM results.')
        _parameter_help(choice,help_text,view_label)
        choice.bind('<<ComboboxSelected>>',lambda _event:self._scan_view_changed(key))

    def _build_c_controls(self,parent):
        row=ttk.Frame(parent,style='Card.TFrame',padding=(12,3,12,4));row.pack(fill='x')
        group=self._displayed_c=ttk.Frame(row,style='Card.TFrame')
        group.pack(side='left')
        self._displayed_c_value=ttk.Label(row,textvariable=self.c_label,style='Card.TLabel',width=12)
        self._displayed_c_value.pack(side='left',padx=4)
        display_label=ttk.Label(group,text='Displayed c',style='Section.TLabel')
        display_label.pack(side='left',padx=(0,3))
        slider=ttk.Scale(group,from_=0,to=1,variable=self.c_index,command=self._slider_changed,
                         state='disabled',length=220)
        slider.pack(side='left')
        slider.bind('<ButtonRelease-1>',lambda e:self.c_index.set(round(self.c_index.get())))
        _parameter_help(slider,'Select the stored c row to display. Moving this slider only changes the plot.',display_label)
        self.c_slider=slider

    def _build_axis_scale_tools(self,parent,export_command,spot_control=False):
        """Reserve complete scale/export controls before flexible plot selectors."""
        flags, parent = self._toolbar_groups(parent) if spot_control else (None, parent)
        export = ttk.Button(parent,text='Export figure…',command=export_command, state='disabled')
        export.pack(side='right')
        if spot_control:
            self._energy_figure_export = export
            self._energy_palette = map_control(flags)
            self._energy_palette.grid(row=0, column=2, padx=(6, 0))
        else:
            self._statistics_figure_export = export
        axes=ttk.Frame(parent,style='Card.TFrame')
        axes.pack(side='right',padx=(0,3))
        editors=self._build_axis_scale_controls(axes)
        if spot_control:
            toggle=ttk.Checkbutton(flags,text='Trace points',variable=self.show_trace_points,
                                   command=self._plot_options_changed)
            self._points_toggle = toggle
            toggle.grid(row=0,column=0,padx=(5,2))
            _parameter_help(toggle,'Show or hide exact calculated points on all energy scan plots. Internal trace points are exact Internal (spectral) calculations at energy/c nodes; exact off-grid traces are additional SURVEY calculations between the entered grid nodes. Hiding these markers changes only the display, not the stored results or fitted scan values.')
            toggle=ttk.Checkbutton(flags,text='Shared spot scale',variable=self.shared_spot_scale,
                                   command=self._plot_options_changed)
            self._spot_toggle = toggle
            toggle.grid(row=0,column=1,padx=(5,2))
            _parameter_help(toggle,'Use the same range for both spot sizes, from zero to the largest horizontal or vertical width in this scan. Log switches to linear for spot sizes. Clear to scale each spot independently.')
        return editors

    def _build_axis_scale_controls(self,parent):
        """Bind to the physical quantity. Its displayed axis depends on the view."""
        options=[('X',self.plot_x_scale,'Photon energy axis.'),
                 ('Y',self.plot_y_scale,'Scale for c. In the map overview this also sets the vertical scale of the source curve.'),
                 ('Z',self.plot_scale,'Curve values or map colours. Power (0.5) uses a square-root display.')]
        editors={}
        for column,(label,variable,help_text) in enumerate(options):
            axis_label=ttk.Label(parent,text=label,style='Card.TLabel')
            axis_label.grid(row=0,column=column*2,padx=(6,3))
            metric_axis=variable is self.plot_scale
            editor=ttk.Combobox(parent,state='readonly',textvariable=variable,
                                values=('linear','log','Power (0.5)') if metric_axis else ('linear','log'),
                                width=11 if metric_axis else 6)
            editor.grid(row=0,column=column*2+1)
            editor.axis_label = axis_label
            editors[label]=editor
            editor.bind('<<ComboboxSelected>>',lambda _event:self._plot_options_changed())
            _parameter_help(editor,help_text+' Changes the display only.',axis_label)
        return editors

    @staticmethod
    def _show_scale_axes(editors, energy, c, value):
        for key, label in zip(('X','Y','Z'), (energy, c, value)):
            editor = editors[key]
            if label:
                editor.axis_label.configure(text=label)
                editor.axis_label.grid()
                editor.grid()
            else:
                editor.axis_label.grid_remove()
                editor.grid_remove()

    def _toggle_axis_options(self):
        if self.scan_views[self._energy_result_view.get()].get() == _FOOTPRINT_VIEW:
            self.export_figure(self._energy_result_view.get())
            return
        self._axis_options_open = not self._axis_options_open
        self._sync_energy_scale_controls()

    def _sync_energy_scale_controls(self, *_):
        key = self._energy_result_view.get()
        view = self.scan_views[key].get()
        footprint = view == _FOOTPRINT_VIEW
        section = view == _TRANSMISSION_C_VIEW
        bragg = view == _BRAGG_CURVE_VIEW
        overview = view == self.overview_label
        self._axis_button.configure(text='Export figure…' if footprint else 'Plot controls…')
        self._sync_plot_exports()
        if self._axis_options_open and not footprint:
            self._axis_options.pack(fill='x', after=self._axis_button.master)
        else:
            self._axis_options.pack_forget()
        if footprint or section:
            self._energy_edges_button.pack_forget()
        elif not self._energy_edges_button.winfo_manager():
            self._energy_edges_button.pack(side='right', padx=(0,6), before=self._energy_view_slot)
        if footprint:
            labels = (None, None, None)
        elif section:
            labels = (None, 'X · c', 'Y · transmission')
        elif bragg:
            labels = ('X', None, 'Y · c')
        elif key == '2d' or _energy_only_result(self.result or {}):
            labels = ('X', None, 'Y')
        else:
            labels = ('X', 'Y' if overview else 'Y · c', 'Z · colour')
        self._show_scale_axes(self._energy_axis_editors, *labels)
        if labels[2] == 'Z · colour':
            self._energy_palette.grid()
        else:
            self._energy_palette.grid_remove()
        spot = overview or self.scan_view_fields.get(view) in ('spot_hor_um', 'spot_ver_um')
        self._spot_toggle.grid() if spot else self._spot_toggle.grid_remove()
        self._points_toggle.grid_remove() if footprint or section else self._points_toggle.grid()
        if hasattr(self, '_reserve_energy_plot'):
            self.root.after_idle(self._reserve_energy_plot)

    def _sync_plot_exports(self):
        point = ((self.result or {}).get('metadata') or {}).get('experiment_point')
        footprint = self.scan_views[self._energy_result_view.get()].get() == _FOOTPRINT_VIEW
        available = self.result is not None and not getattr(self, 'scan_waiting', False)
        exportable = available and (bool(point) if footprint else not self._footprint_only_result())
        self._axis_button.configure(state='normal' if not footprint or exportable else 'disabled')
        self._energy_figure_export.configure(state='normal' if exportable else 'disabled')
        for _, _, _, export in self.scan_buttons:
            export.configure(state='normal' if exportable else 'disabled')
        if hasattr(self, '_statistics_ascii'):
            for button in (self._statistics_ascii, self._statistics_figure_export):
                button.configure(state='normal' if available else 'disabled')

    def _axis_scale_options(self):
        def read(name,default):
            variable=getattr(self,name,None)
            return variable.get() if variable is not None else default
        value=read('plot_scale','Power (0.5)')
        if str(value).strip().lower() in ('power (0.5)','power0.5','power'):
            value='power'
        return dict(scale=value,x_scale=read('plot_x_scale','linear'),
                    y_scale=read('plot_y_scale','log'))

    def _build_source_tab(self):
        self._source_document=None;self._source_result=None;self._source_cache={}
        self._source_job=None;self._source_plot_job=None;self._source_failed_key=None
        self._source_refreshing=False;self._source_range=(1.,1000.)
        self.source_energy=tk.StringVar(value='500');self.source_distance=tk.StringVar(value='10')
        self.source_harmonic=tk.StringVar(value='1');self.source_grid=tk.StringVar(value='181')
        self.source_model=tk.StringVar(value='Detailed (LW)');self.source_ray_count=tk.StringVar(value='100000')
        self.source_current=tk.StringVar(value='');self.source_half_angle=tk.StringVar(value='auto')
        self.source_scale=tk.StringVar(value='linear');self.source_auto=tk.BooleanVar(value=False)
        self.source_view=tk.StringVar(value='2D / 3D')
        self.source_spectrum_range=tk.StringVar(value='Full spectrum')
        self.source_equal_axes=tk.BooleanVar(value=True);self.source_quantity=tk.StringVar(value='Photon density')
        self.source_show_kim = tk.BooleanVar(value=False)
        self.source_status=tk.StringVar(value='Detailed radiation from the RML magnet and electron-beam parameters.')
        self.source_caption=tk.StringVar(value='Finite-distance undulator radiation / detailed dipole Bessel distribution.')
        self.source_parameter_detail=tk.StringVar(value='Select a parameter for its physical definition and normalization.')
        split = ttk.Panedwindow(self.tabs['source'], orient='horizontal', style='Design.TPanedwindow')
        split.pack(fill='both', expand=True, padx=10, pady=(10,8))
        setup = ttk.Frame(split, style='Design.Card.TFrame')
        result = ttk.Frame(split, style='Design.Card.TFrame')
        split.add(setup, weight=0)
        split.add(result, weight=1)
        self._position_control_sash(split)
        run_actions = ttk.Frame(setup, style='Card.TFrame', padding=(8,4,8,7))
        run_actions.pack(side='bottom', fill='x')
        form = _WorkbenchScrollForm(setup)
        form.frame.pack(fill='both', expand=True)
        form.body.configure(padding=(9,8,8,5))
        ttk.Label(form.body, text='Source setup', font=(self.font,12,'bold'), style='Card.TLabel').pack(
            anchor='w', pady=(0,8))
        controls=ttk.Frame(form.body,style='Card.TFrame')
        controls.pack(fill='x')
        controls.columnconfigure(1, weight=1)
        caption=self.source_energy_label=ttk.Label(controls,text='Energy [eV]',style='Card.TLabel')
        caption.grid(row=0,column=0,sticky='w')
        self.source_energy_editor=ttk.Entry(controls,textvariable=self.source_energy,width=12)
        self.source_energy_editor.grid(row=0,column=1,padx=(6,14))
        _parameter_help(self.source_energy_editor, 'Selected photon energy. Gap tuning uses this as the '
                        'monochromator energy and adjusts K to place it at the selected point.', caption)
        self.source_energy_editor.bind('<Return>',lambda e:self._source_tuning_changed())
        self.source_energy_editor.bind('<FocusOut>',lambda e:self._source_tuning_changed())
        caption=ttk.Label(controls,text='Harmonic',style='Card.TLabel')
        caption.grid(row=0,column=2,padx=(4,5))
        self.source_harmonic_editor=ttk.Combobox(controls,textvariable=self.source_harmonic,
            values=tuple(str(h) for h in range(1,52)),state='disabled',width=6)
        self.source_harmonic_editor.grid(row=0,column=3)
        _parameter_help(self.source_harmonic_editor, 'Undulator harmonic for the source calculation. Even harmonics are available for off-axis radiation.', caption)
        self.source_harmonic_editor.bind('<<ComboboxSelected>>',lambda e:self._source_harmonic_changed())
        caption=ttk.Label(controls,text='Source model',style='Card.TLabel')
        caption.grid(row=0,column=4,padx=(14,5),sticky='w')
        self.source_model_editor=ttk.Combobox(controls,textvariable=self.source_model,
            values=('Detailed (LW)','RayUI Gaussian','Compare'),state='readonly',width=17)
        self.source_model_editor.grid(row=0,column=5,sticky='w')
        self.source_model_editor.bind('<<ComboboxSelected>>',lambda e:self._source_model_changed())
        _parameter_help(self.source_model_editor,
            'Detailed (LW) integrates radiation from the RML electron-beam and magnet parameters. '
            'RayUI Gaussian traces the native RML source model. Compare requires On-axis resonance for an undulator.',caption)
        caption=ttk.Label(controls,text='Distance [m]',style='Card.TLabel')
        caption.grid(row=0,column=6,padx=(14,5))
        self.source_distance_editor=ttk.Entry(controls,textvariable=self.source_distance,width=12)
        self.source_distance_editor.grid(row=0,column=7,sticky='w')
        _parameter_help(self.source_distance_editor, 'Distance from the source to the observation plane in metres. Changing it updates the next source calculation.', caption)
        self.source_distance_editor.bind('<Return>',lambda e:self._source_tuning_changed())
        self.source_distance_editor.bind('<FocusOut>',lambda e:self._source_tuning_changed())
        details = self._parameter_panel(form.body, 'Source settings', 'grid',
            summary=((self.source_current, self.source_grid, self.source_model, self.source_ray_count),
                     lambda current, grid, model, rays:
                     (current+' mA' if current else 'RML current') +
                     (f' · Grid {grid}' if model!='RayUI Gaussian' else '') +
                     (f' · {rays or "100000"} rays' if model!='Detailed (LW)' else '')))
        extra = ttk.Frame(details, style='Card.TFrame')
        extra.pack(fill='x')
        extra.columnconfigure(1, weight=1)
        caption=ttk.Label(extra,text='Grid',style='Card.TLabel')
        caption.grid(row=3,column=0,sticky='w',pady=(5,0))
        self.source_grid_editor=ttk.Combobox(extra,textvariable=self.source_grid,values=('121','181','241','321'),state='readonly',width=6)
        self.source_grid_editor.grid(row=3,column=1,sticky='ew',padx=(8,0),pady=(5,0));self.source_grid_editor.bind('<<ComboboxSelected>>',lambda e:self._source_tuning_changed())
        _parameter_help(self.source_grid_editor, 'Number of samples along each transverse axis of the source map. A finer grid increases computation time.', caption)
        for widget in controls.grid_slaves(row=0):
            column = widget.grid_info()['column']
            widget.grid_configure(row=column//2, column=column%2, sticky='ew' if column%2 else 'w',
                                  padx=(8,0) if column%2 else 0, pady=(0,5))
        caption=ttk.Label(extra,text='Current [mA]',style='Card.TLabel')
        caption.grid(row=0,column=0,sticky='w')
        self.source_current_editor=ttk.Entry(extra,textvariable=self.source_current,width=8)
        self.source_current_editor.grid(row=0,column=1,sticky='ew',padx=(8,0),pady=(0,5))
        _parameter_help(self.source_current_editor, 'Storage-ring current in mA for absolute flux and power. The RML supplies the initial value.', caption)
        caption=ttk.Label(extra,text='Half angle [mrad]',style='Card.TLabel')
        caption.grid(row=1,column=0,sticky='w')
        self.source_angle_editor=ttk.Entry(extra,textvariable=self.source_half_angle,width=8)
        self.source_angle_editor.grid(row=1,column=1,sticky='ew',padx=(8,0),pady=(0,5))
        _parameter_help(self.source_angle_editor, 'Angular half-width in both X and Y. Accepted spectrum integrates over this square. Auto selects a source-dependent acceptance.', caption)
        for widget in (self.source_current_editor,self.source_angle_editor):
            widget.bind('<Return>',lambda e:self._source_tuning_changed());widget.bind('<FocusOut>',lambda e:self._source_tuning_changed())
        caption=ttk.Label(extra,text='RayUI rays',style='Card.TLabel')
        caption.grid(row=2,column=0,sticky='w')
        self.source_ray_count_editor=ttk.Entry(extra,textvariable=self.source_ray_count,width=9)
        self.source_ray_count_editor.grid(row=2,column=1,sticky='ew',padx=(8,0))
        _parameter_help(self.source_ray_count_editor,
            'Number of native RAY source rays for the Gaussian approximation. More rays reduce histogram noise but take longer. Compare uses the same count.',caption)
        self.source_ray_count_editor.bind('<Return>',lambda e:self._source_tuning_changed())
        self.source_ray_count_editor.bind('<FocusOut>',lambda e:self._source_tuning_changed())
        options = ttk.Frame(result,style='Card.TFrame',padding=(10,8,10,3))
        options.pack(fill='x')
        self._source_inputs_toggle, _ = self._build_input_toggle(split, setup, options)
        caption=ttk.Label(options,text='Colour',style='Card.TLabel')
        caption.pack(side='left')
        colour=ttk.Combobox(options,textvariable=self.source_scale,values=('linear','log'),state='readonly',width=6)
        colour.pack(side='left',padx=(5,8));colour.bind('<<ComboboxSelected>>',lambda e:self._draw_source())
        _parameter_help(colour, 'Linear or logarithmic colour scale for the 2D and 3D density maps. Changes the display only.', caption)
        self.source_colour_widgets=(caption,colour)
        self.source_equal_editor=ttk.Checkbutton(options,text='Equal X/Y',variable=self.source_equal_axes,command=self._draw_source)
        self.source_equal_editor.pack(side='left')
        _WorkbenchTooltip(self.source_equal_editor,'Give both transverse axes the same physical scale on the 2D map.')
        self.source_update_button=ttk.Button(run_actions,text='Calculate source',style='Run.TButton',
                                            command=lambda:self._start_source_trace(force=True))
        self.source_update_button.pack(fill='x')
        self.source_stop_button=ttk.Button(run_actions,text='Stop',command=self.cancel_calculation,
                                          state='disabled',style='Stop.TButton')
        self.source_stop_button.pack(fill='x',pady=(4,0))
        gap_button = ttk.Button(form.body, text='Gap tuning', style='Action.TButton', command=self._open_gap_tuning)
        _parameter_icon(gap_button, 'rays')
        gap_button.pack(fill='x', pady=(6,2))
        ttk.Label(form.body, textvariable=self.variables['undulator_sync'], style='Muted.TLabel').pack(anchor='w')
        self._source_gap_button = gap_button
        self._source_aperture_button = ttk.Button(form.body, text='Entrance aperture…', style='Action.TButton')
        _parameter_icon(self._source_aperture_button, 'aperture')
        self._source_aperture_button.pack(fill='x', pady=(6,2))
        _WorkbenchTooltip(self._source_aperture_button,
            'Shared with Performance. Changes the accepted harmonic contributions and the exit-slit estimate. '
            'The Flux vs energy reference is independent of this aperture.')
        auto_update=ttk.Checkbutton(form.body,text='Auto update',variable=self.source_auto,
                                   command=self._source_tuning_changed)
        auto_update.pack(anchor='w',pady=(8,0))
        for selector in (self.source_harmonic_editor, self.source_model_editor, self.source_grid_editor):
            form.bind_combobox(selector)
        actions=ttk.Frame(result,style='Card.TFrame',padding=(10,0,10,4))
        actions.pack(fill='x')
        notes, actions = self._toolbar_groups(actions)
        _WorkbenchTooltip(auto_update,'Recalculate automatically after source inputs change. With this off, use Calculate source.')
        display=ttk.Combobox(options,textvariable=self.source_quantity,values=('Photon density','Broadband power','Spectral power'),state='readonly',width=19)
        self.source_quantity_editor=display
        _WorkbenchTooltip(display,'Select photon density, spectral power or energy-integrated power for the spatial maps and central cuts.')
        display.pack(side='left',padx=8);display.bind('<<ComboboxSelected>>',lambda e:self._draw_source())
        self._source_figure_export = ttk.Button(actions,text='Export figure…',command=lambda:self.export_figure('source'),
                   state='disabled',style='Compact.TButton')
        self._source_figure_export.pack(side='right')
        self._source_csv_export=ttk.Button(actions,text='Export ASCII…',style='Compact.TButton',
            command=lambda:self._export_current_plot_data('source','source_plot.txt'))
        self._source_csv_export.pack(side='right',padx=(0,5))
        self._source_table_export=ttk.Button(actions,text='Export parameters…',command=self._export_source_table,
                                             style='Compact.TButton',state='disabled')
        self._source_table_export.pack(side='right',padx=(0,5))
        ttk.Button(notes,text='Source notes…',command=self._show_source_notes,
                   style='Compact.TButton').pack(side='left',padx=(0,5))
        self._result_cache_button(notes, 'source').pack(side='left')
        view_bar=ttk.Frame(result,style='Card.TFrame',padding=(10,0,10,5));view_bar.pack(fill='x')
        caption=ttk.Label(view_bar,text='Plot',style='Card.TLabel')
        caption.grid(row=0,column=0,padx=(0,7))
        chooser=ttk.Combobox(view_bar,textvariable=self.source_view,state='readonly',width=26)
        self.source_view_editor=chooser
        chooser.grid(row=0,column=1);chooser.bind('<<ComboboxSelected>>',lambda e:self._draw_source())
        _parameter_help(chooser, 'Choose the spatial distribution, central cuts, fixed-gap spectrum or tuning curves. '
                        'Plots and model switching after Compare reuse the completed source calculation.', caption)
        self.source_spectrum_controls=ttk.Frame(view_bar,style='Card.TFrame')
        caption=ttk.Label(self.source_spectrum_controls,text='Range',style='Card.TLabel')
        caption.pack(side='left',padx=(12,5))
        spectrum_range=ttk.Combobox(self.source_spectrum_controls,textvariable=self.source_spectrum_range,
            values=('Full spectrum','Selected harmonic'),state='readonly',width=18)
        spectrum_range.pack(side='left')
        _parameter_help(spectrum_range, 'Show the full spectrum or zoom around the selected harmonic. The dashed line marks its on-axis energy.', caption)
        spectrum_range.bind('<<ComboboxSelected>>',lambda e:self._draw_source())
        self.angle_selection = tk.StringVar(value='Overview')
        self.angle_passed = tk.BooleanVar(value=False)
        self.angle_log = tk.BooleanVar(value=True)
        self.angle_compare = tk.BooleanVar(value=False)
        self.angle_controls = ttk.Frame(view_bar, style='Card.TFrame')
        self.angle_beam = tk.StringVar(value='Real electron beam')
        self.angle_beam_picker = ttk.Combobox(self.angle_controls, textvariable=self.angle_beam,
            values=('Real electron beam', 'Single electron'), state='readonly', width=19)
        self.angle_beam_picker.pack(side='left', padx=(6, 0))
        self.angle_beam_picker.bind('<<ComboboxSelected>>', lambda event: self._draw_source())
        _WorkbenchTooltip(self.angle_beam_picker, 'Single electron uses the reference orbit with zero emittance '
                          'and energy spread. Both views use the same ring current and 0.1% photon bandwidth.')
        self.angle_picker = ttk.Combobox(self.angle_controls, textvariable=self.angle_selection,
                                         state='readonly', width=11)
        self.angle_picker.pack(side='left', padx=8)
        self.angle_picker.bind('<<ComboboxSelected>>', self._select_angle_order)
        for label, variable in [('Through aperture', self.angle_passed), ('Log', self.angle_log)]:
            ttk.Checkbutton(self.angle_controls, text=label, variable=variable,
                            command=self._draw_source).pack(side='left')
        self.angle_toggle = ttk.Checkbutton(self.angle_controls, text='Compare tuning',
                                           variable=self.angle_compare, command=self._compare_angles)
        self.angle_toggle.pack(side='left')
        _WorkbenchTooltip(self.angle_toggle, 'Select one H order to compare the current K with its on-axis resonance at the same photon energy.')
        self.source_kim_toggle = ttk.Checkbutton(view_bar,text='Kim reference',variable=self.source_show_kim,
                                                 command=self._draw_source)
        _WorkbenchTooltip(self.source_kim_toggle, 'Kim estimates the central-cone flux from the on-axis intensity and '
                          'the cone solid angle. LW integrates the angular intensity to the first minimum. '
                          'Both use on-axis resonance, the displayed ring current and 0.1% bandwidth.')
        self.source_gap_controls = ttk.Frame(view_bar, style='Card.TFrame')
        gap_label = ttk.Label(self.source_gap_controls, text='Global preset', style='Card.TLabel')
        gap_label.pack(side='left', padx=(12,5))
        preset = ttk.Combobox(self.source_gap_controls, textvariable=self.variables['undulator_sync'],
                              values=PRESETS, state='readonly', width=25)
        preset.pack(side='left')
        _parameter_help(preset, 'Used by internal tracing throughout the Workbench. Fixed K is set explicitly in '
                        'Heatload and Broadband. Use On-axis resonance to compare with RayUI.', gap_label)
        self.source_custom_controls = ttk.Frame(self.source_gap_controls, style='Card.TFrame')
        offset_label = ttk.Label(self.source_custom_controls, text='ΔE from peak [eV]', style='Card.TLabel')
        offset_label.pack(side='left', padx=(0,5))
        offset = ttk.Entry(self.source_custom_controls, textvariable=self.variables['undulator_offset_ev'], width=7)
        offset.pack(side='left')
        _parameter_help(offset, '−20 to +20 eV. Positive values move the monochromator to the blue side of the peak.', offset_label)
        offset.bind('<Return>', lambda _event:self._source_tuning_changed())
        offset.bind('<FocusOut>', lambda _event:self._source_tuning_changed())
        for variable in (self.source_caption,self.source_status):
            # Wrapping follows the available pane width without changing its requested width.
            label=ttk.Label(result,textvariable=variable,style='Muted.TLabel',width=1,
                            wraplength=1000,padding=(11,0,11,3));label.pack(fill='x')
            label.bind('<Configure>',lambda event,w=label:w.configure(wraplength=max(200,event.width-24)))
        split=ttk.Panedwindow(result,orient='horizontal',style='Design.TPanedwindow')
        split.pack(fill='both',expand=True)
        plot = ttk.Frame(split, width=400)
        table = ttk.Frame(split, width=280)
        # A rewrapped placeholder or a resized canvas must not move this sash again.
        for pane, weight in ((plot, 3), (table, 2)):
            pane.pack_propagate(False)
            split.add(pane, weight=weight)
        self._source_result_split = split
        self._source_parameter_pane = table
        self._source_sash_fraction = .71
        self._source_showing_gap = False
        self._source_sash_set=False
        def initial_sash(event):
            if event.width > 600 and not self._source_sash_set and len(split.panes()) == 2:
                split.sashpos(0, int(event.width * self._source_sash_fraction))
                self._source_sash_set = True
        split.bind('<Configure>',initial_sash,add='+')
        self.plot_panels['source']=_WorkbenchPlotPanel(plot)
        self.plot_panels['source'].placeholder.configure(text='Detailed source radiation\nCoherent trajectory integral, including side lobes and even harmonics.\nSelect a source RML, then Calculate source. RAY is not required for this tab.')
        bar=ttk.Frame(table);bar.pack(fill='x')
        ttk.Label(bar,text='Parameters / results',style='Section.TLabel').pack(side='left',padx=8,pady=4)
        body=ttk.Frame(table);body.pack(fill='both',expand=True);body.rowconfigure(0,weight=1);body.columnconfigure(0,weight=1)
        self.source_table=ttk.Treeview(body,columns=('value','unit'),show='tree headings',height=18)
        for key,label,width in [('#0','Parameter',230),('value','Value',120),('unit','Unit',110)]:
            self.source_table.heading(key,text=label);self.source_table.column(key,width=width,minwidth=60,stretch=True)
        sy=ttk.Scrollbar(body,orient='vertical',command=self.source_table.yview);sx=ttk.Scrollbar(body,orient='horizontal',command=self.source_table.xview)
        self.source_table.configure(yscrollcommand=sy.set,xscrollcommand=sx.set)
        self.source_table.grid(row=0,column=0,sticky='nsew');sy.grid(row=0,column=1,sticky='ns');sx.grid(row=1,column=0,sticky='ew')
        detail=ttk.Label(table,textvariable=self.source_parameter_detail,style='Muted.TLabel',width=1,
                         wraplength=340,padding=(8,5),justify='left');detail.pack(fill='x')
        detail.bind('<Configure>',lambda event:detail.configure(wraplength=max(180,event.width-16)))
        def selected(_event):
            keys=self.source_table.selection()
            if keys:self.source_parameter_detail.set(self._source_row_descriptions.get(keys[0],'Value from the source RML or the displayed detailed-radiation calculation.'))
        self.source_table.bind('<<TreeviewSelect>>',selected)

    def _source_inputs(self):
        energy = _energy_input_number(self.source_energy.get(), 'source_energy', 'a photon energy in eV')
        model = self.source_model.get()
        if model not in ('Detailed (LW)', 'RayUI Gaussian', 'Compare'):
            raise ValueError('Choose a Source model.')

        def number(variable, prompt, minimum, maximum=math.inf, *, integer=False):
            try:
                value = float(variable.get().strip().replace(',', '.'))
            except ValueError:
                value = math.nan
            if not math.isfinite(value) or not minimum <= value <= maximum or (integer and not value.is_integer()):
                raise ValueError(prompt)
            return int(value) if integer else value

        distance = number(self.source_distance, 'Set Distance to a value from 0 to 10 m.', 0., 10.)
        grid = number(self.source_grid, 'Choose a Grid size.', 121, 321, integer=True)
        if grid not in (121, 181, 241, 321):
            raise ValueError('Choose a Grid size from the dropdown.')
        rays = 100000
        if self.source_ray_count.get().strip():
            try:
                rays = number(self.source_ray_count, 'Set RayUI rays to an integer from 2 to 5,000,000.',
                              2, 5000000, integer=True)
            except ValueError:
                if model != 'Detailed (LW)':
                    raise
        current = (_energy_input_number(self.source_current.get(), 'source_current', 'a ring current in mA')
                   if self.source_current.get().strip() else None)
        angle = None
        if self.source_half_angle.get().strip().lower() not in ('', 'auto'):
            angle = _energy_input_number(self.source_half_angle.get(), 'source_angle', 'a half angle in mrad')
            if angle > 50.:
                raise ValueError('Set Half angle to at most 50 mrad or enter auto.')
        harmonic = (number(self.source_harmonic, 'Choose a Harmonic from 1 to 51.', 1, 51, integer=True)
                    if source_radiation_parameters(self._source_document)['kind'] == 'undulator' else None)
        return energy,harmonic,distance,grid,current,angle,model,rays

    def _source_key(self):
        config = self._raw_config()
        inputs = self._source_inputs()
        if inputs[6] == 'Compare':
            _require_comparison_gap(self._source_document, config)
        gap = tuple(config.get(key) for key in (
            'undulator_sync','front_width_mm','front_height_mm','exit_slit_height_mm','exit_slit_element',
            'grating_line_density_l_mm','undulator_offset_ev'))
        if self.source_view.get() == 'Angular harmonics':
            gap += ('angle maps',)
        return (self._source_document['rml_sha256'],*inputs,gap)

    def _source_cached_selection(self):
        """Return a cached result for the selected model, including Compare's parts."""
        if not self._source_document:return None
        key=self._source_key();inputs=key[1:9]
        result=self._source_cache.get(key)
        if result is not None:
            if result.get('model')=='compare':
                return result if inputs[6]=='Compare' else result.get({'Detailed (LW)':'detailed','RayUI Gaussian':'rayui'}[inputs[6]])
            return result
        # A completed Compare already contains both single-model results. Reuse
        # them when the user switches tabs/models without running either worker.
        wanted_model=inputs[6]
        for saved_key,saved_result in reversed(tuple(self._source_cache.items())):
            if (saved_result.get('model')=='compare' and len(saved_key)==len(key) and
                    saved_key[:7]==key[:7] and saved_key[8:]==key[8:]):
                part={'Detailed (LW)':'detailed','RayUI Gaussian':'rayui','Compare':'compare'}[wanted_model]
                return saved_result.get(part)
        return None

    def _refresh_source_document(self):
        if not hasattr(self,'source_table'):return
        document=self._scan_rml_document();identity=document.get('rml_sha256') if isinstance(document,dict) else None
        is_undulator = bool(document and 'undulator' in (document.get('source') or {}).get('type', '').lower())
        if is_undulator:
            self._workspace_sync_button.grid()
        else:
            self._workspace_sync_button.grid_remove()
        previous = self._source_document or {}
        if (identity == previous.get('rml_sha256') and
                (document or {}).get('summary', {}).get('path') == previous.get('summary', {}).get('path')):
            return
        self._cancel_gap_exit_flux()
        self._source_document=document;self._source_result=None;self._source_failed_key=None;self._source_refreshing=True
        try:
            if document:
                try:
                    p=source_radiation_parameters(document)
                    self.source_energy.set(f'{p["reference_energy_ev"]:.10g}');self.source_harmonic.set(str(p['reference_harmonic'] or '—'))
                    self.source_current.set('' if p['current_A'] is None else f'{p["current_A"]*1000.:.10g}')
                    self._source_set_energy_range()
                    self.source_status.set('Set energy, distance and harmonic, then Calculate source. Plot selection does not recalculate.')
                except (ValueError,KeyError,TypeError) as error:self.source_status.set('Source model: '+str(error))
                self.source_caption.set(_sr_source_name(document['source'])+' · parameters from current input RML · no source result calculated yet')
            else:self.source_status.set('Use Open RML in the header to load a source.');self.source_caption.set('No source loaded')
            self._populate_source_table()
        finally:self._source_refreshing=False
        self.dirty['source']=True;panel=self.plot_panels['source']
        if panel.figure is not None:
            self._show_empty_source_plot()
        self._sync_source_controls();self._sync_source_spectrum_range();self._schedule_source_trace()

    def _show_empty_source_plot(self):
        figure = Figure(figsize=(9, 5))
        axes = figure.add_subplot()
        axes.set_axis_off()
        axes.text(.5, .5, 'Select Calculate source to display the source radiation.', ha='center', va='center')
        self.plot_panels['source'].replace(figure)
        self._source_showing_gap = False

    def _source_set_energy_range(self):
        if self._source_document is None:return
        p=source_radiation_parameters(self._source_document);current=float(self.source_energy.get())
        if p['kind']=='undulator':
            h=int(self.source_harmonic.get());hi=h*p['zero_field_fundamental_ev'];lo=hi/(1.+p['kmax']**2/2.) if p['kmax'] is not None else hi*.03
            current=min(max(current,lo),hi)
        else:
            lo=min(max(1.e-3,p['critical_energy_ev']*.01),current);hi=max(p['critical_energy_ev']*10.,current)
        self._source_range=(lo,hi)
        text=f'{current:.10g}'
        if not lo<=float(text)<=hi:text=format(current,'.17g')
        self.source_energy.set(text)

    def _source_harmonic_changed(self):
        try:self._source_set_energy_range()
        except (ValueError,TypeError):pass
        self._source_tuning_changed()

    def _source_aperture_changed(self, *_):
        if self._suspend or self._source_refreshing or self.closing:
            return
        if self.source_view.get() in ('Harmonic contributions', 'Gap tuning', 'Angular harmonics'):
            self._source_tuning_changed()

    def _source_tuning_changed(self):
        if self._source_refreshing:return
        if self.source_view.get() == 'Gap tuning':
            self.root.after_idle(self._draw_source)
            return
        if self.source_model.get() == 'Compare' and self._source_document:
            try:
                _require_comparison_gap(self._source_document, self._raw_config())
            except ValueError as exc:
                self.source_status.set(str(exc))
                return
        self._source_failed_key=None;self.source_status.set('Inputs changed. Select Calculate source to apply them.');self._schedule_source_trace()

    def _source_model_changed(self):
        model=self.source_model.get()
        if model=='Detailed (LW)':view='2D / 3D'
        elif model=='RayUI Gaussian':view='2D / 3D'
        else:view='2D comparison'
        self.source_view.set(view)
        self._sync_source_spectrum_range();self._sync_source_controls()
        try:cached=self._source_cached_selection()
        except (ValueError,TypeError,KeyError):cached=None
        if cached is not None:
            self._source_result=cached;self._populate_source_table();self._draw_source()
            self.source_status.set(f'{model} result reused from the completed comparison; no new trace needed.')
            self._source_failed_key=None
        else:
            self._source_result=None
            empty=Figure(figsize=(9,5));ax=empty.add_subplot();ax.axis('off')
            ax.text(.5,.5,'Calculate the selected source model.',ha='center',va='center')
            self.plot_panels['source'].replace(empty)
            self._source_tuning_changed()

    def _schedule_source_trace(self):
        if self._source_job:self.root.after_cancel(self._source_job);self._source_job=None
        if self.source_view.get() == 'Gap tuning':
            return
        if self.source_auto.get() and not self.busy and not self.closing and self._source_document and self.right_tabs.select()==str(self.tabs['source']):
            try:
                if self._source_key()!=self._source_failed_key:self._source_job=self.root.after(650,self._start_source_trace)
            except (ValueError,TypeError,KeyError):pass

    def _sync_source_spectrum_range(self):
        source = (self._source_document or {}).get('source', {})
        model=self.source_model.get()
        view=self.source_view.get()
        shade_label,shade=self.source_colour_widgets
        if model=='Detailed (LW)':
            choices=('2D / 3D','Central cuts','On-axis spectrum','Accepted spectrum','Flux vs energy')
            if 'undulator' in source.get('type','').lower():
                choices+=('Gap tuning','Harmonic contributions','Angular harmonics')
        elif model=='RayUI Gaussian':
            choices=('2D / 3D',)
        else:
            choices=('2D comparison','Central cuts')
        self.source_view_editor.configure(values=choices)
        if view not in choices:
            view=choices[0];self.source_view.set(view)
        self._sync_source_parameter_pane(view)
        spatial=view in ('2D / 3D','2D comparison')
        if spatial:
            shade_label.pack(side='left')
            shade.pack(side='left',padx=(5,8))
            self.source_equal_editor.pack(side='left')
        else:
            for widget in (shade_label,shade,self.source_equal_editor): widget.pack_forget()
        if model=='Detailed (LW)' and view in ('2D / 3D','Central cuts'):
            self.source_quantity_editor.pack(side='left',padx=8)
        else:
            self.source_quantity_editor.pack_forget()
        if model=='Detailed (LW)' and view in ('On-axis spectrum','Accepted spectrum') and 'undulator' in source.get('type','').lower():
            self.source_spectrum_controls.grid(row=0,column=2,sticky='w')
        else:
            self.source_spectrum_controls.grid_remove()
        if model=='Detailed (LW)' and view=='Flux vs energy':
            metadata = (self._source_result or {}).get('metadata', {})
            available = bool(metadata.get('tuning_curves')) and source_has_kim_reference(metadata.get('parameters') or {})
            self.source_kim_toggle.configure(state='normal' if available else 'disabled')
            self.source_kim_toggle.grid(row=0,column=2,sticky='w',padx=(12,0))
        else:
            self.source_kim_toggle.grid_remove()
        if view == 'Gap tuning':
            self.source_energy_label.configure(text='Mono energy [eV]')
            self.source_gap_controls.grid(row=0,column=2,sticky='w')
            if self.variables['undulator_sync'].get() == CUSTOM:
                self.source_custom_controls.pack(side='left', padx=(12,0))
            else:
                self.source_custom_controls.pack_forget()
        else:
            self.source_energy_label.configure(text='Energy [eV]')
            self.source_gap_controls.grid_remove()
        if view == 'Angular harmonics':
            self.angle_controls.grid(row=0, column=2, sticky='w')
            from beamline_core.source_angles import electron_view
            data = self._source_result or {}
            available = 'ideal_angle_orders' in data
            self.angle_beam_picker.configure(state='readonly' if available else 'disabled')
            if not available:
                self.angle_beam.set('Real electron beam')
            orders = electron_view(data, self.angle_beam.get() == 'Single electron').get('angle_orders', ())
            choices = ['Overview', 'All'] + [f'H{h}' if h else 'Below H1' for h in orders]
            self.angle_picker.configure(values=choices)
            if self.angle_selection.get() not in choices:
                self.angle_selection.set('Overview')
            single = self.angle_selection.get().startswith('H')
            if not single:
                self.angle_compare.set(False)
        else:
            self.angle_controls.grid_remove()

    def _select_angle_order(self, event):
        self.angle_compare.set(False)
        self._draw_source()

    def _compare_angles(self):
        if self.angle_compare.get():
            try:
                h = int(self.angle_selection.get()[1:])
                _sr_tune(source_radiation_parameters(self._source_document), self._source_inputs()[0], h)
                cached = self._source_cache.get(self._source_key())
                if cached is not self._source_result or cached is None or cached['metadata'].get('angle_comparison', {}).get('harmonic') != h:
                    self._start_source_trace(force=True)
                    return
            except (ValueError, KeyError) as error:
                self.angle_compare.set(False)
                self.source_status.set(str(error))
                return
        self._draw_source()

    def _sync_source_parameter_pane(self, view):
        split = self._source_result_split
        table = self._source_parameter_pane
        table_visible = str(table) in split.panes()
        width = split.winfo_width()
        if view == 'Gap tuning' and table_visible:
            if self._source_sash_set and width > 600:
                self._source_sash_fraction = split.sashpos(0) / width
            split.forget(table)
        elif view != 'Gap tuning' and not table_visible:
            split.add(table, weight=2)
            self._source_sash_set = width > 600
            if self._source_sash_set:
                split.sashpos(0, int(width * self._source_sash_fraction))

    def _draw_source(self):
        self._source_plot_job=None;self.dirty['source']=True
        self._sync_source_spectrum_range()
        if self.source_view.get() != 'Gap tuning':
            self._cancel_gap_exit_flux()
        self._sync_source_controls()
        if self.right_tabs.select()==str(self.tabs['source']):self._render_source()

    def _populate_source_table(self):
        for item in self.source_table.get_children():self.source_table.delete(item)
        self._source_row_descriptions={}
        if not self._source_document:return
        try:current=float(self.source_current.get()) if self.source_current.get().strip() else None
        except ValueError:current=None
        groups={}
        result=self._source_result
        if isinstance(result,dict) and result.get('model')=='compare':result=result.get('detailed')
        if isinstance(result,dict) and 'phase' in result:result=None
        for row in source_physical_rows(self._source_document,result,current):
            group=row['group']
            if group not in groups:groups[group]=self.source_table.insert('','end',text=group,open=group!='Electron beam')
            key=self.source_table.insert(groups[group],'end',text=row['parameter'],values=(row['value'],row['unit']))
            self._source_row_descriptions[key]=(row['parameter']+': '+row['value']+' '+row['unit']+'\n'+
                (row['description'] or 'Physical parameter from the RML / displayed source calculation.'))

    def _show_source_notes(self):
        if self.source_view.get() == 'Angular harmonics':
            messagebox.showinfo('Angular harmonics',
                'Harmonic sets the tuning. Calculate source samples a 0.1% band at that fixed K. '
                'Single electron uses the reference orbit without divergence, energy spread or plot smoothing. '
                'Its flux is scaled to the same current. Recalculate older results to enable both views. '
                'Overview shows the four strongest emitted orders. Select an order to isolate it without changing K. '
                'Compare tuning adds the same order at its own on-axis resonance.\n\n'
                'The dashed line projects the entrance opening from the source centre. Through aperture '
                'uses actual ray intersections. Percentages refer to each order before the opening. '
                'Totals include rays outside the plot. Log spans four decades. Low N indicates fewer than '
                '100 effective rays.', parent=self.root)
            return
        if self.source_view.get() == 'Harmonic contributions':
            messagebox.showinfo('Harmonic contributions',
                'The internal tracer samples the full 0.1% source band at one photon energy and one K. '
                'After applying the entrance opening, it groups photon weights by the nearest '
                'integer interference order. Overlapping tails make the split approximate. '
                'Flux vs energy uses only the central cone at resonance to compare tuning branches. '
                'The aperture does not change this selection.', parent=self.root)
            return
        if self.source_view.get() == 'Gap tuning':
            messagebox.showinfo('Gap tuning',
                'The curve is the on-axis harmonic intensity at fixed undulator strength K. '
                'The preset sets the monochromator at the harmonic peak, at the geometric on-axis resonance '
                'or at 50% intensity on the high-energy flank. Custom adds an energy offset to the peak.\n\n'
                'The exit-slit marker estimates the maximum transmitted photon flux by scanning the '
                'monochromator at this same K. It uses the Internal tracer, the active entrance aperture '
                'and the exit slit. Change the opening in Performance.',
                parent=self.root)
            return
        md=(self._source_result or {}).get('metadata',{});notes=list(md.get('notes',[]))
        if md.get('model')=='compare':
            notes.extend(['Detailed (LW): coherent finite-distance radiation from the RML electron-beam and undulator parameters.',
                'RayUI Gaussian: independent native RAY source-only trace of the Gaussian source in the RML; no beamline optics are included.',
                'The comparison uses the same requested energy, harmonic, ring current and observation distance. RayUI differences include finite Monte Carlo sampling.'])
            messagebox.showinfo('Source model and definitions','\n\n'.join(notes),parent=self.root);return
        if 'phase' in (self._source_result or {}):
            notes.extend(['RayUI Gaussian: native RAY source-only trace from the Gaussian source parameters in the current RML.',
                'No beamline optics are included. The footprint is a finite-ray Monte Carlo sample; increase the ray count to reduce sampling noise.'])
            messagebox.showinfo('Source model and definitions','\n\n'.join(notes),parent=self.root);return
        if md.get('solver'):notes.append('Numerical model: '+md['solver'])
        if md.get('quadrature'):
            notes.append(f'Longitudinal quadrature: {md["quadrature"]} nodes/period; independent convergence residual {md["integration_error"]:.3g}.')
            notes.append(f'Independent field-check residual {md["field_probe_error"]:.3g}; {md["energy_nodes"]} electron-energy quadrature nodes.')
            if md.get('energy_average_error') is not None:notes.append(f'Electron energy-spread quadrature residual {md["energy_average_error"]:.3g}.')
            if md.get('angular_moment_change') is not None:notes.append(f'Angular flux / RMS use line-resolving quadrature; refinement residual {md["angular_moment_change"]:.3g}.')
        notes.append('Spectral values are per 0.1% BW. Broadband power and line-integrated harmonic power are separate quantities. Energy scans and Side view each use the selected tracer.')
        messagebox.showinfo('Source model and definitions','\n\n'.join(notes),parent=self.root)

    def _export_source_table(self):
        if not self._source_document:return
        path,profile=self._ask_ascii_export('Export physical source parameters','source_parameters.txt')
        if not path:return
        try:
            current=float(self.source_current.get()) if self.source_current.get().strip() else None
            result=self._source_result
            if isinstance(result,dict) and result.get('model')=='compare':result=result.get('detailed')
            if isinstance(result,dict) and 'phase' in result:result=None
            rows=source_physical_rows(self._source_document,result,current,numeric=True)
            rows.sort(key=lambda row:row['parameter']!='Harmonic')
            labels=[f"{row['parameter']} [{row['unit']}]" if row['unit'] else row['parameter']
                    for row in rows]
            repeated={label for label in labels if labels.count(label)>1}
            header=[f"{row['group']} · {label}" if label in repeated else label
                    for label,row in zip(labels,rows)]
            with csv_table(path,header,profile=profile) as write_row:
                write_row(row['value'] for row in rows)
            self.status.set('Physical source parameters exported')
        except Exception as error:messagebox.showerror('Export source parameters',str(error),parent=self.root)

    def _sync_source_controls(self):
        if not hasattr(self,'source_update_button'):return
        valid=self._source_document is not None;enabled=valid and not self.busy
        for widget in (self.source_energy_editor,self.source_distance_editor,self.source_current_editor,self.source_angle_editor):widget.configure(state='normal' if enabled else 'disabled')
        try:tunable=valid and source_radiation_parameters(self._source_document)['kind']=='undulator'
        except (ValueError,KeyError,TypeError):tunable=False
        self._source_gap_button.configure(state='normal' if enabled and tunable else 'disabled')
        self.source_harmonic_editor.configure(state='readonly' if enabled and tunable else 'disabled')
        self.source_grid_editor.configure(state='readonly' if enabled and self.source_model.get()!='RayUI Gaussian' else 'disabled')
        self.source_ray_count_editor.configure(state='normal' if enabled and self.source_model.get() in ('RayUI Gaussian','Compare') else 'disabled')
        self.source_model_editor.configure(state='readonly' if enabled else 'disabled')
        self.source_update_button.configure(state='normal' if enabled else 'disabled')
        if self.source_view.get() == 'Angular harmonics':
            self.angle_toggle.configure(state='normal' if enabled and self.angle_selection.get().startswith('H') else 'disabled')
        gap_view = self.source_view.get() == 'Gap tuning'
        self._source_table_export.configure(state='normal' if valid and not gap_view else 'disabled')
        has_export = getattr(self, '_source_gap_export_ready', False) if gap_view else self._source_result is not None
        if self.source_view.get() == 'Harmonic contributions':
            has_export = bool((self._source_result or {}).get('metadata',{}).get('harmonic_contributions'))
        if self.source_view.get() == 'Angular harmonics':
            has_export = 'angle_orders' in (self._source_result or {})
        self._source_csv_export.configure(state='normal' if has_export else 'disabled')
        self._source_figure_export.configure(state='normal' if has_export else 'disabled')
        self.source_stop_button.configure(state='normal' if self.busy and self._worker_kind=='source' and not self.cancel_requested else 'disabled')

    def _start_source_trace(self,force=False):
        self._source_job=None
        if self.busy or self.closing or not self._source_document:return
        fresh = 'source' in self._fresh_results
        if self.source_view.get() == 'Gap tuning' and self.variables['undulator_sync'].get() in PRESETS:
            if force and getattr(self, '_gap_exit_results', None):
                self._gap_exit_results = {key:value for key,value in self._gap_exit_results.items()
                                          if not isinstance(value, str)}
            self._draw_source()
            return
        try:
            key=self._source_key()
            if not force and not fresh and key in self._source_cache:
                self._source_result=self._source_cache[key];self._populate_source_table();self._draw_source()
                self.source_status.set(f'{self.source_model.get()} result reused from this session.');return
            if not force and not fresh:
                cached=self._source_cached_selection()
                if cached is not None:
                    self._source_cache[key]=cached;self._source_result=cached;self._populate_source_table();self._draw_source()
                    self.source_status.set(f'{self.source_model.get()} result reused from the completed comparison.');return
            energy,harmonic,distance,grid,current,angle,selected_model,rays=self._source_inputs()
            model={'Detailed (LW)':'detailed','RayUI Gaussian':'rayui','Compare':'compare'}[selected_model]
            raw=self._raw_config();source_path=resolve_rml_path(raw['rml_path'])
            directory=Path(raw['output_dir']).expanduser().resolve()/('source_'+_gui_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            directory.mkdir(parents=True,exist_ok=False);output=directory/'source_radiation.npz';cancel=directory/'cancel.requested';request=directory/'request.json'
            config={key:raw.get(key) for key in ('undulator_sync','undulator_offset_ev','output_dir','ray_executable','front_width_mm',
                'front_height_mm','exit_slit_height_mm','exit_slit_element','grating_line_density_l_mm')}
            config['rml_path']=str(source_path)
            request.write_text(json.dumps(dict(config=config,rml_sha256=self._source_document['rml_sha256'],model=model,ray_rays=rays,
                angle_maps=self.source_view.get() == 'Angular harmonics',
                angle_compare=(int(self.angle_selection.get()[1:]) if self.source_view.get() == 'Angular harmonics'
                               and self.angle_compare.get() and self.angle_selection.get().startswith('H') else None),
                energy_eV=energy,harmonic=harmonic,distance_m=distance,grid_size=grid,current_mA=current,half_angle_mrad=angle,cancel_file=str(cancel),
                tuning_cache_directory=None if fresh else str(Path(raw['output_dir']).expanduser().resolve()/'source_cache')),indent=2),encoding='utf-8')
            env=worker_environment(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            kwargs=dict(stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,env=env)
            if os.name=='nt':kwargs['creationflags']=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
            else:kwargs['start_new_session']=True
            process=subprocess.Popen(workbench_command(WORKBENCH_ENTRY,'--source-trace',str(request),str(output)),**kwargs)
            self.process=process;self._worker_kind='source';self.busy=True;self.cancel_requested=False;self._cancel_at=None
            self._fresh_run_started('source')
            self.cancel_file=cancel;self._source_output=output;self._source_pending_key=key;self._source_error=None
            self._execution_snapshot=None;self.started=time.monotonic();self._stage_started=self._last_activity=self.started
            labels={'detailed':'Detailed source radiation','rayui':'RayUI Gaussian source trace','compare':'Detailed / RayUI source comparison'}
            self._stage_name=labels[model];self._reset_stage_eta();self.progress['value']=0;self.remaining.set('Remaining  —');self._monitor.set_worker_pid(process.pid)
            self.source_status.set(labels[model]+f': {energy:g} eV'+('' if harmonic is None else f' · H{harmonic}')+f' · {distance:g} m'+(f' · {grid}² grid' if model!='rayui' else f' · {rays:,} rays'))
            self.status.set(labels[model]+' running');self._sync_activity()
            def read_source():
                try:
                    for line in process.stdout:
                        for segment in line.rstrip('\r\n').split('\r'):
                            if self.EVENT_PREFIX in segment:
                                try:self.queue.put(('source_event',json.loads(segment.split(self.EVENT_PREFIX,1)[1].strip())))
                                except json.JSONDecodeError:self.queue.put(('log',segment))
                            elif segment:self.queue.put(('log',segment))
                finally:self.queue.put(('source_exit',process.wait()))
            threading.Thread(target=read_source,name='source-radiation-output',daemon=True).start()
        except Exception as error:
            self.source_status.set('Source: '+str(error));self._source_failed_key=locals().get('key');self._event_log('Source: '+str(error))

    def _handle_source_event(self,event):
        self._last_activity=time.monotonic();kind=event.get('type');message=event.get('message') or event.get('stage')
        stage=str(event.get('stage') or 'Source')
        if stage!=getattr(self,'_stage_name',''):
            self._stage_name=stage;self._stage_started=self._last_activity;self.progress['value']=0
        if kind=='error':self._source_error=message or 'Source calculation failed'
        if event.get('percent') is not None:self.progress['value']=float(event['percent'])
        self._update_stage_remaining(event,self._last_activity)
        if message:self.source_status.set(str(message));self._event_log('Source · '+str(message))
        if event.get('traceback'):self._append_log(str(event['traceback']))

    def _finish_source_trace(self,code):
        if not self.cancel_requested and code==0:
            try:
                result=load_source_result(self._source_output);self._source_result=result;self._source_document=result['metadata']['rml_document']
                self._mark_source_archive(result, self._source_output)
                self._source_cache[self._source_pending_key]=result
                while len(self._source_cache)>4:self._source_cache.pop(next(iter(self._source_cache)))
                self._populate_source_table();self._draw_source();self.progress['value']=100
                model=self.source_model.get()
                self.source_status.set('Detailed and RayUI Gaussian results ready for comparison.' if model=='Compare' else
                    'RayUI Gaussian source trace ready.' if model=='RayUI Gaussian' else
                    'Angular radiation shown: the selected plane lies inside the source.' if result['metadata']['angular_view'] else 'Detailed finite-distance radiation ready.')
                self._source_failed_key=None
            except Exception as error:self._source_error=str(error)
        if self.cancel_requested:self.source_status.set('Source calculation cancelled; previous result retained.')
        elif code or self._source_error:
            self.source_status.set('Source failed: '+str(self._source_error or f'worker exit {code}'));self._source_failed_key=self._source_pending_key
        self.busy=False;self.process=None;self._monitor.set_worker_pid(None);self.remaining.set('Remaining  —')
        self.status.set('Source cancelled' if self.cancel_requested else 'Source failed · see Run log' if code or self._source_error else 'Source ready')
        self.activity.set('No source calculation process is active');self._worker_kind='scan';self._sync_activity()

    def _render_source(self):
        if self.source_view.get() == 'Gap tuning' and self._source_document:
            self._render_gap_tuning()
            return
        if self._source_result is None:
            if self._source_showing_gap:
                self._show_empty_source_plot()
                self.source_caption.set('Source settings from the active RML')
                self.source_status.set('Select Calculate source to display this plot.')
            return
        try:
            view=self.source_view.get()
            if view == 'Angular harmonics':
                from beamline_core.source_angles import angle_figure, electron_view
                single = self.angle_beam.get() == 'Single electron'
                result = electron_view(self._source_result, single)
                ref = result['metadata'].get('angle_comparison') or {}
                if self.angle_compare.get() and self.angle_selection.get() != 'H'+str(ref.get('harmonic')):
                    self.angle_compare.set(False)
                figure = angle_figure(result, self.angle_selection.get(), self.angle_passed.get(),
                                      'log' if self.angle_log.get() else 'linear', self.angle_compare.get())
                self.source_caption.set(('Fixed K · nearest harmonic · 0.1% BW · ' +
                                         ('unsmoothed · zero emittance and energy spread' if single else 'smoothed density · full-angle totals'))
                                        if 'angle_orders' in result else 'Select Calculate source for angular maps.')
                self.plot_panels['source'].replace(figure)
                self.dirty['source'] = False
                self._source_showing_gap = False
                return
            model=self.source_model.get();distance=float(self.source_distance.get())
            if model=='Compare':
                figure=create_source_comparison_figure(self._source_result,distance_m=distance,view=view,
                    scale=self.source_scale.get(),aspect='equal' if self.source_equal_axes.get() else 'auto')
                md=self._source_result['metadata']
                caption=f'{md.get("source_name","Source")} · {md["energy_ev"]:g} eV'+('' if md.get('harmonic') is None else f' · H{md["harmonic"]}')+f' · Detailed (LW) vs RayUI Gaussian · {distance:g} m'
                if md.get('verified_gap'):
                    caption += ' · Verified on-axis resonance · 0.1% BW'
            elif model=='RayUI Gaussian':
                figure=create_source_figure(self._source_result,distance_m=distance,scale=self.source_scale.get(),
                    aspect='equal' if self.source_equal_axes.get() else 'auto',view=view)
                md=self._source_result['metadata']
                caption=f'{md.get("source_name","Source")} · {md["energy_ev"]:g} eV'+('' if md.get('harmonic') is None else f' · H{md["harmonic"]}')+f' · RayUI Gaussian · {distance:g} m'
            else:
                figure=create_source_figure(self._source_result,distance_m=distance,scale=self.source_scale.get(),aspect='equal' if self.source_equal_axes.get() else 'auto',
                    quantity=self.source_quantity.get(),view=view,spectrum_range=self.source_spectrum_range.get(),
                    show_kim=self.source_show_kim.get())
                md=self._source_result['metadata']
            if model=='Detailed (LW)':
                location=(f'far field · ±{md["half_angle_mrad"]:.5g} mrad in X and Y' if view=='Accepted spectrum' else
                    'far field · θ = 0' if view=='On-axis spectrum' else
                    f'distance {md["distance_m"]:g} m · '+('angular radiation' if md['angular_view'] else 'finite-distance screen'))
                if view == 'Flux vs energy' and md['parameters']['kind'] == 'undulator':
                    location = 'far field · on-axis resonance reference'
                if view == 'Harmonic contributions':
                    location = 'Internal trace · entrance aperture at its RML position'
                self.source_caption.set(f'{md["source_name"]} · displayed {md["energy_ev"]:g} eV'+('' if md['harmonic'] is None else f' · H{md["harmonic"]}')+' · '+location+' · detailed radiation from RML parameters')
            else:self.source_caption.set(caption)
            self.plot_panels['source'].replace(figure);self.dirty['source']=False
            self._source_showing_gap = False
        except Exception as error:self.source_status.set('Source plot: '+str(error))

    def _render_gap_tuning(self):
        try:
            document = self._source_document
            mode = self.variables['undulator_sync'].get()
            energy = float(self.source_energy.get())
            harmonic = int(self.source_harmonic.get())
            offset = self.variables['undulator_offset_ev'].get().strip()
            if mode in PRESETS:
                key = (document['rml_sha256'], mode, energy, harmonic, offset if mode == CUSTOM else '')
                previous = getattr(self, '_gap_plot_data', None)
                if previous is None or previous[0] != key:
                    data = calculate_gap_tuning(document, {'undulator_sync':mode, 'undulator_offset_ev':offset},
                        energy, None, harmonic, lambda:None, lambda *_:None)
                    result = {'metadata':{'source_name':_sr_source_name(document['source']), 'gap_tuning':data}}
                    self._gap_plot_data = (key, result)
                result = self._gap_plot_data[1]
                try:
                    self._update_gap_exit_flux(document, result['metadata']['gap_tuning'])
                except ValueError as error:
                    self._cancel_gap_exit_flux()
                    self.source_status.set('Exit-flux peak unavailable · ' + str(error))
            else:
                metadata = (self._source_result or {}).get('metadata', {})
                saved_gap = metadata.get('gap_tuning') or {}
                if saved_gap.get('selected') != mode or metadata.get('harmonic') != harmonic or metadata.get('energy_ev') != energy:
                    metadata = {}
                result = {'metadata': metadata}
                self.source_status.set('Select Calculate source to update this saved synchronization mode.')
            figure = create_source_figure(result, view='Gap tuning')
            self.source_caption.set('On-axis harmonic spectrum at a fixed undulator setting')
            self.plot_panels['source'].replace(figure)
            self._source_showing_gap = True
            self._source_gap_export_ready = bool(result.get('metadata', {}).get('gap_tuning'))
            self._sync_source_controls()
            self.dirty['source'] = False
        except (ValueError, KeyError) as error:
            self._source_gap_export_ready = False
            self._sync_source_controls()
            self.source_status.set(str(error))

    def _cancel_gap_exit_flux(self):
        if running := getattr(self, '_gap_exit_job', None):
            running[1].set()
            self._gap_exit_job = None

    def _update_gap_exit_flux(self, document, data):
        data.pop('exit_flux_peak', None)
        config = self._raw_config()
        settings = {key:config.get(key) for key in ('output_dir','grating_line_density_l_mm','exit_slit_element',
                                                    'exit_slit_height_mm','front_width_mm','front_height_mm')}
        settings['current_mA'] = self.source_current.get().strip()
        controls = _heat_controls(document, settings)
        effective = controls['effective']
        opening = effective.get('front_aperture') or {}
        key = (document['rml_sha256'], data['harmonic'], round(data['k'], 12), settings['current_mA'],
               controls.get('exit_slit_name'), controls.get('grating_name'),
               effective.get('grating_line_density_l_mm'), effective.get('exit_slit_height_mm'),
               opening.get('width_mm'), opening.get('height_mm'))
        running = getattr(self, '_gap_exit_job', None)
        if running and running[0] != key:
            self._cancel_gap_exit_flux()
            running = None
        if reason := gap_flux_obstruction(controls):
            self.source_status.set('Exit-flux peak unavailable · ' + reason)
            return
        if not data['k']:
            self.source_status.set('Exit-flux peak unavailable · Zero undulator field.')
            return
        if not hasattr(self, '_gap_exit_results'):
            self._gap_exit_results = {}
        saved = self._gap_exit_results.get(key)
        if saved is not None:
            if isinstance(saved, str):
                self.source_status.set('Exit-flux peak unavailable · ' + saved + ' Select Calculate source to retry.')
            else:
                data['exit_flux_peak'] = saved
                self.source_status.set('Exit-flux marker from an internal monochromator scan at this fixed K.')
            return
        self.source_status.set('Calculating exit-slit flux peak at fixed K…')
        if running is not None:
            return
        stopped = threading.Event()
        self._gap_exit_job = (key, stopped)

        def cancel():
            if stopped.is_set():
                raise CalculationCancelled('Exit-flux scan superseded.')

        profile = dict(data)
        fresh = 'source' in self._fresh_results

        def work():
            try:
                if fresh:
                    import tempfile
                    with tempfile.TemporaryDirectory(prefix='beamline-gap-') as folder:
                        result = gap_exit_flux_peak(document, dict(settings, output_dir=folder), profile, cancel)
                else:
                    result = gap_exit_flux_peak(document, settings, profile, cancel)
            except CalculationCancelled:
                return
            except Exception as error:
                result = str(error)
            self.queue.put(('gap_exit_flux', (key, stopped, result)))

        threading.Thread(target=work, name='gap-exit-flux', daemon=True).start()
        if fresh:
            self._fresh_run_started('source')

    def _finish_gap_exit_flux(self, key, stopped, result):
        running = getattr(self, '_gap_exit_job', None)
        if running != (key, stopped):
            return
        self._gap_exit_job = None
        self._gap_exit_results[key] = result
        if len(self._gap_exit_results) > 8:
            self._gap_exit_results.pop(next(iter(self._gap_exit_results)))
        if self.source_view.get() == 'Gap tuning' and self.right_tabs.select() == str(self.tabs['source']):
            self._draw_source()


    def _build_transport_controls(self, tab, *, compact=False, vertical=False):
        hints = {
            'energy_eV': 'Monochromator setting in eV. Undulator tuning controls whether the selected harmonic follows it.',
            'current_mA': 'Storage-ring current in mA used for absolute photon flux and power.',
            'sampling': _HEAT_SAMPLING_HELP,
            'harmonic': 'Undulator harmonic used to relate K and resonance energy. Grating order is selected separately.',
            'k': 'Dimensionless undulator strength. A tuning mode can calculate it from the requested resonance.',
            'front_width_mm': 'Full horizontal opening of the entrance aperture in mm. Available when a suitable upstream aperture is identified.',
            'front_height_mm': 'Full vertical opening of the entrance aperture in mm. Performance, Heatload and Broadband share this opening.',
            'c_factor': 'PGM fixed-focus constant. A multilayer PGM uses the Bragg-matched operating point automatically.',
            'source_setting': 'Tune K to the mono energy, derive the mono energy from K, or set both independently. Harmonic refers to the undulator resonance.',
            'exit_slit_height_mm': 'Full opening in the dispersive direction (RML openingHeight). 0.050 mm = 50 µm. Zero closes the slit. Clear the field to use the RML value. The setting is shared with Heatload and Scan.',
        }
        widgets = {}
        def row():
            group = ttk.Frame(tab, style='Card.TFrame', padding=(10,2 if compact else 3))
            group.pack(fill='x')
            return group
        def field(parent, key, title, width=10, values=None):
            group = ttk.Frame(parent, style='Card.TFrame')
            if vertical:
                group.pack(fill='x', pady=(0,4))
            else:
                group.pack(side='left', padx=(0,8))
            caption=ttk.Label(group, text=title, style='Card.TLabel')
            if compact or vertical:
                caption.pack(side='left',padx=(0,4))
            else:
                caption.pack(anchor='w')
            if values is None:
                widget = ttk.Entry(group, textvariable=self._heat_values[key], width=width, style='Compact.TEntry')
                widget.bind('<KeyRelease>', lambda event:self._heatload_input_changed())
                widget.bind('<Return>', lambda event:self._start_heatload())
            else:
                widget = ttk.Combobox(group, textvariable=self._heat_values[key], width=width,
                                      values=values, state='readonly', style='Compact.TCombobox')
                widget.bind('<<ComboboxSelected>>', lambda event:self._heatload_input_changed())
            if vertical:
                widget.pack(side='right', fill='x', expand=True, padx=(4,0))
            else:
                widget.pack(side='left' if compact else 'top')
            widgets[key] = widget
            _parameter_help(widget, hints[key], caption)
            return widget
        first = row()
        field(first, 'energy_eV', 'Mono energy [eV]', 9 if compact else 12)
        field(first, 'c_factor', 'c', 7)
        field(first, 'current_mA', 'Current [mA]', 9)
        field(first, 'sampling', 'Sampling', 10, tuple(_HEAT_COUNTS))
        widgets['sample_count'] = ttk.Label(first,style='Muted.TLabel')
        widgets['sample_count'].pack(side='top' if vertical else 'left',anchor='w',pady=(0,4))
        widgets['sideview'] = ttk.Button(first, command=self._heat_adopt_sideview, style='Compact.TButton')
        widgets['sideview'].pack(side='top' if vertical else 'left',
                                 anchor='w' if vertical else 'center' if compact else 's')
        widgets['crystals'] = ttk.Checkbutton(first,text='Rotate crystals at E',
            variable=self._heat_retune, command=self._heatload_input_changed)
        widgets['crystals'].pack(side='top' if vertical else 'left',
                                 anchor='w' if vertical else 'center' if compact else 's', padx=4)
        _WorkbenchTooltip(widgets['crystals'], 'Rotate crystals about their stored centres. A physical fixed-exit translation needs its own geometry.')
        second = self._parameter_panel(tab, 'Undulator tuning', 'rays',
            summary=((self._heat_values['harmonic'], self._heat_values['k'],self._heat_values['source_setting']),
                     lambda h, k, setting: f"H{h} · K {k or 'auto'} · {setting}"))
        tuning_button = self._parameter_panels[-1][0]
        field(second, 'source_setting', 'Undulator' if compact else 'Undulator tuning', 23,
              (_HEAT_TUNE_ENERGY,_HEAT_TUNE_K,_HEAT_INDEPENDENT))
        field(second, 'harmonic', 'Harmonic', 5, tuple(str(i) for i in range(1,52)))
        field(second, 'k', 'K', 9 if compact else 13)
        front = self._parameter_panel(tab, 'Aperture and exit slit', 'aperture',
            summary=((self._heat_values['front_width_mm'],self._heat_values['front_height_mm'],
                      self._heat_values['exit_slit_height_mm']),
                     lambda w,h,s: f"{w or 'RML'} × {h or 'RML'} mm · Slit {s or 'RML'} mm"))
        field(front, 'front_width_mm', 'Entrance width [mm]' if compact else 'Aperture width [mm]', 8 if compact else 13)
        field(front, 'front_height_mm', 'Height [mm]' if compact else 'Aperture height [mm]', 8 if compact else 13)
        if not compact:
            aperture_hint = ttk.Label(front, textvariable=self._heat_aperture_label, style='Muted.TLabel')
            aperture_hint.pack(side='top' if vertical else 'left', anchor='w' if vertical else 's')
            if vertical:
                aperture_hint.bind('<Configure>', lambda event:
                    aperture_hint.configure(wraplength=max(80,event.width)))
        slit = field(front, 'exit_slit_height_mm', 'Exit slit opening [mm]', 8 if compact else 13)
        slit.bind('<FocusOut>',lambda event:self._refresh_pgm_controls(),add='+')
        slit_note=ttk.Label(front, textvariable=self.rml_control_hints['exit_slit_height_mm'],style='Muted.TLabel')
        if compact or vertical:
            slit_note.pack(side='top' if vertical else 'left',fill='x',expand=True)
            slit_note.bind('<Configure>',lambda event:slit_note.configure(wraplength=max(100,event.width)))
        else:
            slit_note.pack(side='left',anchor='s')
        widgets['tuning_button'] = tuning_button
        self._transport_widgets.append(widgets)
        return widgets

    def _preview_transport_tuning(self):
        p = self._transport_source
        if not p or p['kind'] != 'undulator':
            return
        v = self._heat_values
        mode = v['source_setting'].get()
        try:
            h = int(v['harmonic'].get())
            if mode == _HEAT_TUNE_ENERGY:
                if self.variables['undulator_sync'].get() == ON_AXIS:
                    k = _sr_tune(p, float(v['energy_eV'].get()), h)['k']
                    v['k'].set(repr(k))
                else:
                    v['k'].set('')
            else:
                k = float(v['k'].get())
                if not math.isfinite(k) or k < 0.:
                    raise ValueError('Invalid K.')
            if mode == _HEAT_TUNE_K:
                v['energy_eV'].set(format(h*p['zero_field_fundamental_ev']/(1.+k*k/2.), '.12g'))
        except (ValueError, TypeError, OverflowError):
            if mode == _HEAT_TUNE_K:
                v['energy_eV'].set('')
            if mode == _HEAT_TUNE_ENERGY:
                v['k'].set('')

    def _build_broadband_tab(self):
        hints = {
            'element': 'Select a beamline element to inspect its footprint and spectrum.',
            'side': 'Incident shows rays reaching this element. Outgoing shows rays leaving after clipping and optical response.',
            'quantity': 'Select photon flux or radiant power as the weighting for the intensity footprint and spectrum.',
            'order': 'Signed order at the latest grating. Incident at that grating still refers to the upstream beam.',
            'window': 'Passband zoom is centred on the mono energy or on (m/m₀) times that energy for an order of the same sign. The dashed line is the nominal reference.',
            'extent': 'Beam core enlarges the weighted central extent. All hits covers the full range of the transported coordinates. The spectrum always uses the full footprint.',
        }
        tab = self.tabs['broadband']
        split = ttk.Panedwindow(tab, orient='horizontal', style='Design.TPanedwindow')
        split.pack(fill='both', expand=True, padx=10, pady=(10,8))
        setup = ttk.Frame(split, style='Design.Card.TFrame')
        result = ttk.Frame(split, style='Design.Card.TFrame')
        split.add(setup,weight=0)
        split.add(result,weight=1)
        self._position_control_sash(split)
        actions = ttk.Frame(setup, style='Card.TFrame', padding=8)
        actions.pack(side='bottom', fill='x')
        form = _WorkbenchScrollForm(setup)
        form.frame.pack(fill='both', expand=True)
        form.body.configure(padding=(4,9,4,4))
        ttk.Label(form.body,text='Broadband setup',style='Card.TLabel',
                  font=(self.font,12,'bold'),padding=(10,0)).pack(anchor='w',pady=(0,6))
        transport = self._build_transport_controls(form.body,vertical=True)
        for control in transport.values():
            if isinstance(control, ttk.Combobox):
                form.bind_combobox(control)
        self._bb_vars = {key:tk.StringVar(value=value) for key,value in (
            ('element',''), ('side','Outgoing'), ('order','All orders'), ('quantity','Photon flux'),
            ('harmonic','All'),
            ('window','Full spectrum'), ('extent','Beam core'), ('footprint_colour','Intensity'),
            ('energy_scale','Auto (95% flux)'))}
        self._bb_log = tk.BooleanVar(value=True)
        self._bb_smooth_footprint = tk.BooleanVar(value=False)
        self._bb_smooth_spectrum = tk.BooleanVar(value=True)
        self._bb_editors = {}
        self._bb_run = ttk.Button(actions, text='Calculate broadband', style='Run.TButton', command=self._start_heatload)
        self._bb_run.pack(fill='x')
        _parameter_help(self._bb_run, 'Calculate broadband transport for both Heatload and Broadband using the shared beamline, aperture and source settings.')
        self._bb_stop = ttk.Button(actions, text='Stop', style='Stop.TButton', command=self.cancel_calculation)
        self._bb_stop.pack(fill='x',pady=(4,0))
        self._bb_notes = ttk.Button(actions, text='Model / balance…', command=self._show_heatload_notes, style='Compact.TButton')
        self._bb_notes.pack(fill='x',pady=(4,0))
        result_actions = ttk.Frame(result,style='Card.TFrame',padding=(8,5))
        result_actions.pack(fill='x')
        plot_actions, result_actions = self._toolbar_groups(result_actions)
        self._bb_inputs_toggle, _ = self._build_input_toggle(split, setup, result_actions)
        self._bb_export = ttk.Button(result_actions, text='Export figure…', style='Compact.TButton', command=self._export_broadband_figure)
        self._bb_export.pack(side='right')
        self._bb_export_data = ttk.Button(result_actions, text='Export data…', style='Compact.TButton',
                                         command=self._export_broadband_data)
        self._bb_export_data.pack(side='right',padx=(0,5))
        self._result_cache_button(result_actions, 'power').pack(side='right', padx=(0,5))
        _WorkbenchTooltip(self._bb_export_data, 'Export the displayed footprint and spectrum as numeric data.')
        selection = ttk.Frame(result,style='Card.TFrame',padding=(8,0,8,5))
        selection.pack(fill='x')
        dialog = self._bb_settings_dialog = tk.Toplevel(self.root)
        dialog.withdraw()
        dialog.title('Broadband · Plot settings')
        dialog.transient(self.root)
        dialog.protocol('WM_DELETE_WINDOW',dialog.withdraw)
        dialog.bind('<Escape>',lambda event:dialog.withdraw())
        settings = ttk.Frame(dialog,style='Card.TFrame',padding=12)
        settings.pack(fill='both',expand=True)

        def show_settings():
            if dialog.state()=='withdrawn':
                _show_workbench_anchored_dialog(dialog, self._bb_plot_settings, modal=False)
            dialog.lift()
            dialog.focus_set()

        self._bb_plot_settings = ttk.Button(plot_actions,text='Plot settings…',style='Compact.TButton',
                                           command=show_settings)
        self._bb_plot_settings.pack(side='left')
        self._bb_refine = ttk.Button(plot_actions,text='Refine',style='Compact.TButton',state='disabled',
                                     command=lambda:self._start_heatload(refine=True))
        self._bb_refine.pack(side='left',padx=(5,0))
        _WorkbenchTooltip(self._bb_refine,'Recalculate the displayed result with more start rays.')
        hints.update({
            'harmonic': 'All sums all source harmonics. By harmonic plots each contribution with its share '
                        'of the selected spectral window. Hn filters the spectrum and footprint. '
                        'Below H1 denotes radiation below the first resonance midpoint. Low N means '
                        'fewer than 100 effective packets in the window. Use Refine for more samples.',
            'footprint_colour': 'Photon energy colours individual photon-weighted sample hits in eV. '
                                'Smooth footprint shows the photon-weighted local mean energy from all hits.',
            'energy_scale': 'Auto maps the middle 95% of photon flux in the visible area to the colour scale. '
                            'Distinct end colours mark values outside this range. Full range includes the extrema. '
                            'In smooth mode opacity follows photon density.',
        })

        def plot_field(parent, row, column, key, title, choices=()):
            group = ttk.Frame(parent,style='Card.TFrame')
            group.grid(row=row,column=column,sticky='ew',padx=(0,6),pady=(0,4))
            caption=ttk.Label(group, text=title, style='Card.TLabel')
            caption.pack(anchor='w')
            combo = ttk.Combobox(group, textvariable=self._bb_vars[key], width=10, values=choices,
                                 state='readonly', style='Compact.TCombobox')
            combo.pack(fill='x')
            combo.bind('<<ComboboxSelected>>', lambda event:self._broadband_changed())
            self._bb_editors[key] = combo
            _parameter_help(combo, hints[key], caption)

        for column,(key,title,choices) in enumerate((
                ('element','Element',()), ('side','Stream',()), ('order','Grating order',()),
                ('harmonic','Undulator harmonic',()), ('footprint_colour','Footprint colour',('Intensity','Photon energy')))):
            selection.columnconfigure(column,weight=2 if key=='element' else 1)
            plot_field(selection,0,column,key,title,choices)
        for column in range(3):
            settings.columnconfigure(column,weight=1)
        for slot,(key,title,choices) in enumerate((
                ('quantity','Quantity',('Photon flux','Power')),
                ('window','Spectrum zoom',tuple(_BROADBAND_WINDOWS)),
                ('extent','Footprint area',('Beam core','All hits')),
                ('energy_scale','Energy colour range',('Auto (95% flux)','Full range')))):
            plot_field(settings,slot//3,slot%3,key,title,choices)
        self._bb_display_checks = []
        for column,(label,var,tip) in enumerate((
                ('Smooth footprint',self._bb_smooth_footprint,'Smooth the spatial distribution in mm. Switch off for raw cells or individual hit energies.'),
                ('Smooth spectrum',self._bb_smooth_spectrum,'The full-band estimate pools bins according to their photon or power weights. Zoom crops the same curve. Switch off for the original bin densities.'),
                ('Log spectrum Y',self._bb_log,'Use a logarithmic vertical scale for the spectrum to reveal weaker contributions.'))):
            button = ttk.Checkbutton(settings,text=label,variable=var,command=self._broadband_changed)
            button.grid(row=2,column=column,sticky='w')
            self._bb_display_checks.append(button)
            _WorkbenchTooltip(button,tip)
        ttk.Button(settings,text='Close',style='Compact.TButton',command=dialog.withdraw).grid(
            row=3,column=2,sticky='e',pady=(8,0))
        for variable in (self._heat_caption, self._heat_status):
            label = ttk.Label(result, textvariable=variable, style='Muted.TLabel', padding=(10,0,10,2))
            label.pack(fill='x')
            label.bind('<Configure>',lambda event, widget=label:
                       widget.configure(wraplength=max(100,event.width-20)))
        self.plot_panels['broadband'] = _WorkbenchPlotPanel(result)
        self.plot_panels['broadband'].placeholder.configure(text='Calculate broadband to see the footprint and spectrum at each beamline element.')
        self._broadband_changed()

    def _broadband_changed(self):
        if not hasattr(self, '_bb_editors'):
            return
        stages = (self._heat_result or {}).get('broadband', ())
        def choices(key, values, fallback=None):
            widget, var = self._bb_editors[key], self._bb_vars[key]
            widget.configure(values=values, state='readonly' if len(values)>1 else 'disabled')
            if var.get() not in values:
                var.set(fallback if fallback in values else (values[0] if values else ''))
        elements = [f'{s["index"]+1}. {s["name"]}' for s in stages]
        choices('element', elements)
        self._bb_index = elements.index(self._bb_vars['element'].get()) if elements else None
        stage = stages[self._bb_index] if elements else None
        sides = [side for side in ('Incident','Outgoing') if stage and _broadband_side(stage, side) is not None]
        choices('side', sides, 'Outgoing')
        stream = _broadband_side(stage, self._bb_vars['side'].get()) if stage else None
        orders = []
        if stream is not None and stream['grating'] is not None:
            orders = stages[stream['grating']].get('solved_orders') or stream['orders']
        if stream is not None and stream['grating'] is not None:
            choices('order', ['All orders', *(f'm = {m:+d}' for m in orders)])
        else:
            choices('order', ['Before grating' if any(s['kind']=='grating' for s in stages) else 'No grating'])
        source_stream = stages[0]['streams'].get('Outgoing', {}) if stages else {}
        if stream is not None and source_stream.get('harmonics'):
            choices('harmonic', ['All', 'By harmonic', *(
                f'H{h}' if h else 'Below H1' for h in source_stream['harmonics'])])
        else:
            undulator = stages and self._heat_result['source'].get('kind') == 'undulator'
            choices('harmonic', ['Recalculate' if undulator else 'N/A'])
        for key in ('quantity','window','extent'):
            self._bb_editors[key].configure(state='readonly' if stream is not None else 'disabled')
        self._bb_editors['footprint_colour'].configure(state='readonly' if stream is not None else 'disabled')
        use_energy = stream is not None and self._bb_vars['footprint_colour'].get()=='Photon energy'
        self._bb_editors['energy_scale'].configure(state='readonly' if use_energy else 'disabled')
        state = 'normal' if stream is not None else 'disabled'
        for widget in (self._bb_export,self._bb_export_data,*self._bb_display_checks):
            widget.configure(state=state)
        self._bb_notes.configure(state='normal' if stages else 'disabled')
        self.dirty['broadband'] = True
        self._sync_heatload_controls()
        if self.right_tabs.select() == str(self.tabs['broadband']):
            self._render_broadband()

    def _render_broadband(self):
        panel = self.plot_panels['broadband']
        stages = (self._heat_result or {}).get('broadband')
        if not stages:
            if panel.figure is not None:
                figure = panel.make_figure()
                ax = figure.add_subplot()
                ax.set_axis_off()
                ax.text(.5,.5,'Calculate broadband for this beamline.', ha='center', va='center', transform=ax.transAxes)
                panel.replace(figure)
        else:
            v = {k:item.get() for k,item in self._bb_vars.items()}
            order = int(v['order'].split('=')[1]) if v['order'].startswith('m = ') else None
            panel.replace(create_broadband_figure(self._heat_result, self._bb_index, v['side'], order,
                v['quantity'], v['window'], v['extent'], self._bb_log.get(), figure=panel.make_figure(),
                raw_cells=not self._bb_smooth_footprint.get(), smooth_footprint=self._bb_smooth_footprint.get(),
                smooth_spectrum=self._bb_smooth_spectrum.get(), footprint_colour=v['footprint_colour'],
                energy_scale=v['energy_scale'], split_harmonics=v['harmonic']=='By harmonic',
                harmonic=(0 if v['harmonic']=='Below H1' else
                          int(v['harmonic'][1:]) if v['harmonic'].startswith('H') else None)))
        self.dirty['broadband'] = False

    def _export_broadband_figure(self):
        figure = self.plot_panels['broadband'].figure
        if figure is None:
            return
        path = ask_save_file(parent=self.root, title='Export broadband figure',
            defaultextension='.png', initialfile='broadband.png', filetypes=[('PNG','*.png'), ('PDF','*.pdf'), ('SVG','*.svg')])
        if path:
            try:
                figure.savefig(path, dpi=180, bbox_inches='tight')
            except (OSError, ValueError) as error:
                messagebox.showerror('Export broadband figure', str(error), parent=self.root)

    def _export_broadband_data(self):
        element = self._bb_vars['element'].get()
        stream = self._bb_vars['side'].get()
        harmonic = self._bb_vars['harmonic'].get()
        filename = _safe_stem(f'broadband_{element}_{stream}_{harmonic}').lower()
        self._export_current_plot_data('broadband',f'{filename}.txt')

    def _build_heatload_tab(self):
        hints = {
            'element': 'Optic or experimental plane for the footprint and power balance.',
            'quantity': 'Choose the power deposited on, arriving at or leaving this element, as available. Units are W/mm².',
            'scale': 'Linear or logarithmic colour scale for power density.',
            'extent': 'Show the complete optic or zoom to the illuminated footprint.',
            'view': 'The 3D surface uses height for power density (W/mm²). Large grids use fewer vertices for rotation. The 3D footprint shows the cell colours on the optic plane.',
            'resolution': 'Auto (smooth) estimates the footprint from the original weighted hits. Grey shows the optic. Choose raw cells to inspect the histogram. Raw auto checks sample support and scatter.',
        }
        tab = self.tabs['heatload']
        self._heat_document = None
        self._heat_result = None
        self._heat_result_path = None
        self._heat_error = None
        self._heat_elements = {}
        self._heat_editors = {}
        self._heat_values = {key:tk.StringVar(value=value) for key,value in (
            ('energy_eV',''), ('c_factor',''), ('current_mA',''),
            ('source_setting',_HEAT_TUNE_ENERGY), ('k',''), ('harmonic',''),
            ('element',''), ('quantity','incident'), ('view','2D heatmap'), ('scale','Linear'),
            ('extent','Full optic'), ('resolution',_HEAT_SMOOTH),
        )}
        self._heat_values['sampling'] = self._heat_sampling
        for key in ('exit_slit_height_mm','front_width_mm','front_height_mm'):
            self._heat_values[key] = self.variables[key]
        self._transport_widgets = []
        self._transport_source = self._heat_front = None
        self._heat_aperture_label = tk.StringVar(value='Entrance aperture')
        self._heat_retune = tk.BooleanVar(value=False)
        self._heat_equal = tk.BooleanVar(value=False)
        self._heat_lock_colour = tk.BooleanVar(value=False)
        self._heat_colour_max = None
        self._heat_status = tk.StringVar(value='Select an input RML in Files.')
        self._heat_caption = tk.StringVar(value='Broadband power at a fixed beamline setting · units W and W/mm²')
        self._heat_info = tk.StringVar(value='')

        def bar(parent, padding=(10,3)):
            row = ttk.Frame(parent,style='Card.TFrame',padding=padding)
            row.pack(fill='x')
            return row

        def field(row, key, label, width, choices, callback):
            group = ttk.Frame(row,style='Card.TFrame')
            group.pack(side='left',padx=(0,8))
            caption=ttk.Label(group,text=label,style='Card.TLabel')
            caption.pack(side='left',padx=(0,4))
            control = ttk.Combobox(group,values=choices,state='readonly',style='Compact.TCombobox',
                                   textvariable=self._heat_values[key],width=width)
            control.bind('<<ComboboxSelected>>',lambda event:callback())
            control.pack(side='left')
            self._heat_editors[key] = control
            _parameter_help(control, hints[key], caption)
            return control

        work_area = self._heat_work_area = ttk.Panedwindow(tab, orient='horizontal', style='Design.TPanedwindow')
        inputs = self._heat_input_panel = ttk.Frame(work_area, style='Design.Card.TFrame')
        output = ttk.Frame(work_area, style='Design.Card.TFrame')
        actions = self._heat_setup_actions = ttk.Frame(inputs,style='Card.TFrame',padding=(8,4,8,7))
        actions.pack(side='bottom',fill='x')
        self._heat_form = _WorkbenchScrollForm(inputs)
        self._heat_form.frame.pack(fill='both', expand=True)
        self._heat_form.body.configure(padding=(3,8,4,5))
        ttk.Label(self._heat_form.body,text='Heatload setup',style='Card.TLabel',
                  font=(self.font,12,'bold'),padding=(10,0)).pack(anchor='w',pady=(0,6))
        self.heatload_run_button = ttk.Button(actions,text='Calculate power',
            command=self._start_heatload,style='Run.TButton')
        self.heatload_run_button.pack(fill='x')
        _parameter_help(self.heatload_run_button, 'Calculate broadband transport for both Heatload and Broadband using the shared beamline, aperture and source settings.')
        self._heat_stop_button = ttk.Button(actions,text='Stop',command=self.cancel_calculation,style='Stop.TButton')
        secondary = ttk.Frame(actions,style='Card.TFrame')
        secondary.pack(fill='x',pady=(3,0))
        self._heat_notes_button = ttk.Button(secondary,text='Model / balance…',
            command=self._show_heatload_notes,style='Compact.TButton')
        self._heat_notes_button.pack(side='left')
        self._heat_inputs_visible = True
        self._heat_settings = ttk.Frame(self._heat_form.body,style='Card.TFrame')
        self._heat_settings.pack(fill='x')
        widgets = self._build_transport_controls(self._heat_settings,compact=True,vertical=True)
        for widget in widgets.values():
            if isinstance(widget, ttk.Combobox):
                self._heat_form.bind_combobox(widget)
        self._heat_editors.update(widgets)
        self._heat_sideview_button = widgets['sideview']
        self._heat_retune_button = widgets['crystals']
        self._heat_status_label=ttk.Label(self._heat_form.body,textvariable=self._heat_status,
                                        style='Muted.TLabel',padding=(10,0,10,2))
        self._heat_status_label.pack(fill='x')
        self._heat_status_label.bind('<Configure>',lambda event:self._heat_status_label.configure(
            wraplength=max(200,event.width-22)))

        views = bar(tab,(10,6,10,3))
        self._heat_result_view = tk.StringVar(value='heatload')
        for column,(key,(title,hint)) in enumerate(self.HEAT_VIEWS.items()):
            views.columnconfigure(column,weight=1,uniform='heatload_views')
            selector=ttk.Radiobutton(views,text=title,value=key,variable=self._heat_result_view,
                style='HeatView.TRadiobutton',command=self._show_heatload_view)
            selector.grid(row=0,column=column,sticky='ew',padx=(0,6 if column<2 else 0))
            _WorkbenchTooltip(selector,hint)
        self._heat_view_hint = tk.StringVar(value=self.HEAT_VIEWS['heatload'][1])
        guide=ttk.Label(tab,textvariable=self._heat_view_hint,style='Muted.TLabel',padding=(10,1,10,5))
        guide.pack(fill='x')
        guide.bind('<Configure>',lambda event:guide.configure(wraplength=max(180,event.width-20)))
        work_area.pack(fill='both',expand=True,padx=10,pady=(3,7))
        work_area.add(inputs,weight=0)
        work_area.add(output,weight=1)
        self._position_control_sash(work_area)
        selectors = self._heat_element_group = bar(output,(8,4,8,2))
        optic_row = bar(selectors,(0,0))
        self._heat_settings_toggle, self._set_heat_panel_visible = self._build_input_toggle(
            work_area, inputs, optic_row)
        self._heat_settings_toggle.configure(command=lambda: self._show_heatload_inputs(not self._heat_inputs_visible))
        field(optic_row,'element','Element',30,(),callback=self._heatload_element_changed)
        self._heat_view_separator = ttk.Separator(output)
        self._heat_view_separator.pack(fill='x',padx=8,pady=(2,2))

        results = ttk.Frame(output,style='Card.TFrame')
        results.pack(fill='both',expand=True)
        power = ttk.Frame(results,style='Card.TFrame')
        cooling = ttk.Frame(results,style='Card.TFrame')
        comparison = ttk.Frame(results,style='Card.TFrame')
        self._heat_result_sections = {'heatload':power,'cooling':cooling,'thermal_compare':comparison}
        display = bar(power,(10,1,10,2))
        field(display,'quantity','Power [W/mm²]',15,(),callback=self._draw_heatload)
        field(display,'view','View',13,('2D heatmap','3D surface','3D footprint'),callback=self._draw_heatload)
        scale_row = bar(power,(10,1,10,2))
        field(scale_row,'resolution','Detail',14,
                     (_HEAT_SMOOTH, _HEAT_RAW_AUTO, *(f'Raw cells · {d}' for d in _HEAT_GRID_DIVISIONS)),
                     callback=self._draw_heatload)
        field(scale_row,'scale','Colour',7,('Linear','Log'),callback=self._draw_heatload)
        field(scale_row,'extent','Area',11,('Footprint','Full optic'),callback=self._draw_heatload)
        display_actions = self._heat_power_actions = ttk.Frame(selectors,style='Card.TFrame')
        self._result_cache_button(display_actions, 'power').pack(side='right', padx=(5,0))
        self._heat_figure_button=ttk.Button(display_actions,text='Export figure…',command=self._export_heatload_figure,style='Compact.TButton')
        self._heat_figure_button.pack(side='right')
        self._heat_csv_button=ttk.Button(display_actions,text='Export ASCII…',command=self._export_heatload_map,style='Compact.TButton')
        self._heat_csv_button.pack(side='right',padx=(0,5))
        lock = ttk.Checkbutton(display_actions,text='Hold colour scale',variable=self._heat_lock_colour,command=self._draw_heatload)
        lock.pack(side='left',anchor='s')
        _WorkbenchTooltip(lock,'Keep the current W/mm² colour limit when comparing apertures or quantities.')
        equal = ttk.Checkbutton(display_actions,text='Equal axes',variable=self._heat_equal,command=self._draw_heatload)
        equal.pack(side='left',anchor='s')
        _WorkbenchTooltip(equal,'Show one millimetre at the same scale on both spatial axes.')

        split = ttk.Panedwindow(power,orient='horizontal')
        split.pack(fill='both',expand=True)
        plot, data = ttk.Frame(split), ttk.Frame(split, padding=(8,4,7,4))
        split.add(plot,weight=4)
        split.add(data,weight=1)
        self._heat_sash_set = False
        def place_sash(event):
            if event.width > 500 and not self._heat_sash_set:
                split.sashpos(0,max(280,event.width-249))
                self._heat_sash_set = True
        split.bind('<Configure>',place_sash,add='+')
        self.plot_panels['heatload'] = _WorkbenchPlotPanel(plot)
        self.plot_panels['heatload'].placeholder.configure(
            text='Set the operating point above and calculate absorbed power.\n'
                 'One run supplies power maps for all elements.')
        ttk.Label(data,text='Power balance',style='Section.TLabel').pack(anchor='w',pady=(4,7))
        table_frame = ttk.Frame(data)
        table_frame.pack(fill='both',expand=True)
        self._heat_table = ttk.Treeview(table_frame,columns=('value',),show='tree headings',height=11)
        scroll = ttk.Scrollbar(table_frame,orient='vertical',command=self._heat_table.yview)
        self._heat_table.configure(yscrollcommand=scroll.set)
        self._heat_table.heading('#0',text='Quantity')
        self._heat_table.heading('value',text='Value')
        self._heat_table.column('#0',width=148,minwidth=80,stretch=True)
        self._heat_table.column('value',width=83,minwidth=55,anchor='e')
        scroll.pack(side='right',fill='y')
        self._heat_table.pack(side='left',fill='both',expand=True)
        detail = ttk.Label(data,textvariable=self._heat_info,style='Muted.TLabel',justify='left',
                           padding=(0,7,0,0),wraplength=230)
        detail.pack(fill='x')
        detail.bind('<Configure>',lambda event:detail.configure(wraplength=max(130,event.width-5)))
        self._build_heatload_cooling_controls(cooling)
        self._build_thermal_comparison_controls(comparison)
        self._show_heatload_view()
        self._sync_heatload_controls()

    def _show_heatload_inputs(self, show):
        self._heat_inputs_visible = show
        self._set_heat_panel_visible(show)

    def _update_heat_view_hint(self):
        active = self._heat_result_view.get()
        if self._scan_rml_document() is None:
            hint = 'Open a beamline RML to use the Heatload calculations.'
        elif active == 'cooling' and not getattr(self, '_heat_result', None):
            hint = 'Start with Calculate power in Power maps. Then choose the optic and its FEM material here.'
        elif active == 'thermal_compare' and not self.thermal_selection:
            hint = 'Use Optics & materials to select at least one heated optic for Steady comparison.'
        elif active == 'thermal_compare':
            count = len(self.thermal_selection)
            hint = f'{count} {"optic" if count == 1 else "optics"} selected. Use Steady comparison at fixed energies or a transient scan for ramps.'
        else:
            hint = self.HEAT_VIEWS[active][1]
        self._heat_view_hint.set(hint)

    def _show_heatload_view(self):
        active = self._heat_result_view.get()
        self._update_heat_view_hint()
        comparison_active = active == 'thermal_compare'
        self._set_heat_panel_visible(not comparison_active and self._heat_inputs_visible)
        if comparison_active:
            self._heat_element_group.pack_forget()
            self._heat_view_separator.pack_forget()
        else:
            results = self._heat_result_sections[active].master
            self._heat_view_separator.pack(fill='x',padx=8,pady=(2,2),before=results)
            self._heat_element_group.pack(fill='x',before=self._heat_view_separator)
        if active=='cooling' and self._cooling_optic_index() is None:
            label = next((name for name, optic in self._heat_elements.items()
                          if optic['index'] in self._cooling_optic_indices), None)
            if label:
                self._heat_values['element'].set(label)
                self._heatload_element_changed()
        for key,controls in (('heatload',self._heat_power_actions),('cooling',self._heat_cooling_plot_controls)):
            if active==key:
                controls.pack(fill='x',expand=True)
            else:
                controls.pack_forget()
        for key, section in self._heat_result_sections.items():
            if key != active:
                section.pack_forget()
        self._heat_result_sections[active].pack(fill='both',expand=True)
        if active == 'cooling':
            self._cooling_setup.pack(fill='x',before=self._heat_settings)
            self._cooling_actions.pack(fill='x',after=self.heatload_run_button,pady=(4,0))
        else:
            self._cooling_setup.pack_forget()
            self._cooling_actions.pack_forget()
        self._refresh_optic_geometry_warnings()
        self._sync_stage_visibility()
        self._render_current()

    def _build_thermal_comparison_controls(self,parent):
        self._thermal_result = self._thermal_result_path = None
        self._running_thermal = False
        self.thermal_selection = set()
        self.thermal_input_hash = None
        self._thermal_energy = tk.StringVar()
        self._thermal_c = tk.StringVar()
        self._thermal_view = tk.StringVar(value=_FOOTPRINT_VIEW)
        self._thermal_detail = tk.StringVar()
        self._thermal_detail_points = {}
        self._thermal_sweep_settings = {}
        split = ttk.Panedwindow(parent, orient='horizontal', style='Design.TPanedwindow')
        split.pack(fill='both', expand=True, padx=10, pady=(4,6))
        setup = ttk.Frame(split, style='Design.Card.TFrame')
        results = ttk.Frame(split, style='Design.Card.TFrame')
        split.add(setup, weight=0)
        split.add(results, weight=1)
        self._position_control_sash(split)
        actions = ttk.Frame(setup, style='Card.TFrame', padding=(8,4,8,7))
        actions.pack(side='bottom', fill='x')
        form = _WorkbenchScrollForm(setup)
        form.frame.pack(fill='both', expand=True)
        form.body.configure(padding=(9,8,8,5))
        ttk.Label(form.body, text='Comparison setup', font=(self.font,12,'bold'), style='Card.TLabel').pack(
            anchor='w', pady=(0,8))
        settings=ttk.Frame(form.body,style='Card.TFrame')
        settings.pack(fill='x')
        thermal=ttk.Frame(form.body,style='Card.TFrame')
        thermal.pack(fill='x')

        def field(row,label,variable,width,help_text,choices=None,*,sidebar=True):
            group = ttk.Frame(row, style='Card.TFrame')
            if sidebar:
                group.pack(fill='x', pady=(1,3))
            else:
                group.pack(side='left', fill='x', padx=(0,8))
            caption=ttk.Label(group,text=label,style='Card.TLabel')
            caption.pack(side='left', padx=(0,6))
            if choices is None:
                editor=ttk.Entry(group,textvariable=variable,width=width,style='Compact.TEntry')
            else:
                editor=ttk.Combobox(group,textvariable=variable,values=choices,width=width,
                                    state='readonly',style='Compact.TCombobox')
                if sidebar:
                    form.bind_combobox(editor)
            editor.pack(side='right',fill='x',expand=True)
            _parameter_help(editor,help_text,caption)
            return editor

        self._thermal_energy_entry=field(settings,'Energies [eV]',self._thermal_energy,26,
            f'Enter up to {MAX_COMPARISON_ENERGIES} energies separated by commas or semicolons. Use a decimal point. '
            'Each energy uses the reachable harmonic with the highest on-axis LW central-cone flux.')
        self._thermal_energy_entry.bind('<Return>',lambda event:self.thermal_compare_button.invoke())
        self._thermal_c_entry=field(settings,'c',self._thermal_c,10,
                                    'Fixed-focus constant for the PGM. Multilayer pairs are aligned automatically.',())
        self._thermal_optics=field(settings,'Optics',self.variables['optics_mode'],9,
                                   'Accurate uses the RML optical material response.',('fast','accurate'))
        self.thermal_sampling=field(settings,'Sampling',self._heat_sampling,10,
                                    _HEAT_SAMPLING_HELP,tuple(_HEAT_COUNTS))
        self.thermal_sampling.bind('<<ComboboxSelected>>',lambda event:self._heatload_input_changed())
        self._thermal_slit_entry=field(settings,'Exit slit gap [mm]',self.variables['exit_slit_height_mm'],8,
                                       'Full exit-slit opening for both traces. Blank uses the RML opening.')
        self._thermal_slit_entry.bind('<FocusOut>',lambda event:self._refresh_pgm_controls(),add='+')
        aperture=ttk.Frame(form.body,style='Card.TFrame',padding=(0,4))
        aperture.pack(fill='x',before=thermal)
        aperture_hint = 'Full clear entrance opening in mm. Shared with Power maps and Cooling & deformation. Blank uses the RML opening.'
        self._thermal_aperture_editors=(
            field(aperture,'Aperture width [mm]',self._heat_values['front_width_mm'],8,aperture_hint),
            field(aperture,'Height [mm]',self._heat_values['front_height_mm'],8,aperture_hint),
        )
        for editor in self._thermal_aperture_editors:
            editor.bind('<KeyRelease>', lambda event:self._heatload_input_changed())
        aperture_note = ttk.Label(aperture,textvariable=self._heat_aperture_label,style='Muted.TLabel')
        aperture_note.pack(fill='x')
        aperture_note.bind('<Configure>', lambda event: aperture_note.configure(wraplength=max(80,event.width)))
        self._thermal_temperature=field(thermal,'Coolant [°C]',self._cooling_values['temperature'],7,
                                        'Shared with Cooling & deformation.')
        self._thermal_conductivity=field(thermal,'k override [W/(m·K)]',
            self._cooling_values['conductivity'],8,
            'Leave blank to use each material’s conductivity curve. A value sets a uniform k for all optics in the FEM.')
        for editor in (self._thermal_temperature,self._thermal_conductivity):
            editor.bind('<KeyRelease>',lambda event:self._cooling_input_changed())
        self.thermal_elements_button=ttk.Button(thermal,text='Optics & materials…',
            command=self._choose_thermal_elements,style='Compact.TButton')
        self.thermal_elements_button.pack(fill='x',pady=(3,0))

        panel_toolbar = ttk.Frame(results, style='Card.TFrame', padding=(8,4,8,2))
        panel_toolbar.pack(fill='x')
        self._thermal_inputs_toggle, _ = self._build_input_toggle(split, setup, panel_toolbar)
        geometry_row=ttk.Frame(results,style='Card.TFrame',padding=(10,0))
        geometry_row.pack(fill='x')
        geometry_row.columnconfigure(0,weight=1)
        self._thermal_geometry_warning=self._build_optic_geometry_warning(geometry_row)
        self._thermal_geometry_warning.grid(row=0,column=0,sticky='ew')
        self._thermal_geometry_warning.grid_remove()

        self.thermal_compare_button=ttk.Button(actions,text='Steady comparison',
            command=lambda:self.start_calculation(point_action='thermal'),style='Run.TButton')
        self.thermal_compare_button.pack(fill='x',pady=(3,0))
        _WorkbenchTooltip(self.thermal_compare_button,
            'Compare the beam with and without heatload at each entered energy. Both runs use the same broadband start rays. '
            'The selected optics are deformed in the heated trace.')
        self._thermal_sweep_buttons={}
        for mode,label,hint in (
            ('hysteresis','Hysteresis scan','Scan up and back on one harmonic with a moving broadband heat load.'),
            ('full','Transient full scan','Scan up across the configured energy range and hold at each harmonic change.')):
            button=ttk.Button(actions,text=label+'…',style='Run.TButton',
                              command=lambda mode=mode:self._configure_thermal_sweep(mode))
            button.pack(fill='x',pady=(3,0))
            self._thermal_sweep_buttons[mode]=button
            _WorkbenchTooltip(button,hint)
        self._thermal_stop=ttk.Button(actions,text='Stop',command=self.cancel_calculation,style='Stop.TButton')
        self._thermal_stop.pack(fill='x',pady=(3,0))
        files=ttk.Frame(results,style='Card.TFrame',padding=(10,5,10,3))
        files.pack(fill='x')
        self._thermal_open=ttk.Button(files,text='Open comparison…',
            command=lambda:self.open_result(thermal=True),style='Compact.TButton')
        self._thermal_open.pack(side='left',padx=(0,5))
        view = ttk.Frame(results,style='Card.TFrame',padding=(10,0,10,4))
        view.pack(fill='x')
        self._thermal_plot_selector=field(view,'View',self._thermal_view,23,
            'Choose the visualization for the current Heatload result.',(_FOOTPRINT_VIEW,),sidebar=False)
        self._thermal_plot_selector.bind('<<ComboboxSelected>>',lambda event:self._draw_thermal_comparison())
        self._thermal_detail_row=ttk.Frame(files,style='Card.TFrame')
        self._thermal_detail_selector=field(self._thermal_detail_row,'Detail at',self._thermal_detail,23,
            'Show the footprint, spectrum and beam metrics for this operating point.',(),sidebar=False)
        self._thermal_detail_selector.bind('<<ComboboxSelected>>',self._show_thermal_point)
        self._thermal_export_figure=ttk.Button(files,text='Export figure…',
            command=lambda:self.export_figure('thermal_compare'),style='Compact.TButton')
        self._thermal_export_figure.pack(side='right')
        self._thermal_export_csv=ttk.Button(files,text='Export ASCII…',
            command=lambda:self.export_data(thermal=True),style='Compact.TButton')
        self._thermal_export_csv.pack(side='right',padx=(0,5))
        self._result_cache_button(files, 'thermal').pack(side='right', padx=(0,5))
        panel=self.plot_panels['thermal_compare']=_WorkbenchPlotPanel(results)
        panel.placeholder.configure(text='Select optics and compare the focus, spectrum and flux with and without deformation.')
        panel.frame.bind('<Configure>',lambda event:self._performance_resized('thermal_compare',event),add='+')

    def _build_heatload_cooling_controls(self, parent):
        self._cooling_results={}
        self._cooling_errors={}
        self._cooling_result_path=None
        self._cooling_items={}
        self._cooling_optic_indices=set()
        self._thermal_materials={}
        self._cooling_running=False
        self._cooling_input_result=None
        self._cooling_values={
            'temperature':tk.StringVar(value='20'),
            'conductivity':tk.StringVar(),
            'plot':tk.StringVar(value='Overview'),
        }
        self._cooling_material=tk.StringVar()
        self._cooling_status=tk.StringVar(value='Calculate absorbed power first to supply the FEM heat maps.')
        self._cooling_selection_hint=tk.StringVar()
        controls = self._cooling_setup = ttk.Frame(self._heat_form.body,
                                                   style='Card.TFrame',padding=(10,2,10,9))
        ttk.Label(controls,text='Cooling & deformation',style='Section.TLabel').pack(anchor='w',pady=(0,5))
        material = ttk.Frame(controls,style='Card.TFrame')
        material.pack(fill='x')
        material_label=ttk.Label(material,text='FEM material',style='Card.TLabel')
        material_label.pack(side='left',padx=(0,5))
        self._cooling_material_editor=ttk.Combobox(material,textvariable=self._cooling_material,
            values=tuple(THERMAL_MATERIALS),width=10,state='readonly',style='Compact.TCombobox')
        self._cooling_material_editor.pack(side='right',fill='x',expand=True)
        self._heat_form.bind_combobox(self._cooling_material_editor)
        self._cooling_material_editor.bind('<<ComboboxSelected>>',self._cooling_material_changed)
        _parameter_help(self._cooling_material_editor,
            'Bulk substrate for the selected optic in Cooling and Beam comparison. Optical absorption uses the RML.',
            material_label)
        self._cooling_profile_button=ttk.Menubutton(controls,text='Optic geometry…',
            style='Compact.TMenubutton',direction='below',state='disabled')
        self._cooling_profile_menu=tk.Menu(self._cooling_profile_button,tearoff=False)
        self._cooling_profile_button.configure(menu=self._cooling_profile_menu)
        self._cooling_profile_button.pack(anchor='w',pady=(4,0))
        coolant = ttk.Frame(controls,style='Card.TFrame')
        coolant.pack(fill='x',pady=(4,0))
        ttk.Label(coolant,text='Coolant [°C]',style='Card.TLabel').pack(side='left',padx=(0,5))
        self._cooling_temp_entry=ttk.Entry(coolant,textvariable=self._cooling_values['temperature'],
            width=10,style='Compact.TEntry')
        self._cooling_temp_entry.pack(side='right',fill='x',expand=True)
        self._cooling_temp_entry.bind('<KeyRelease>',lambda event:self._cooling_input_changed())
        self._cooling_temp_entry.bind('<Return>',lambda event:self._start_cooling_calculation())
        conductivity = ttk.Frame(controls,style='Card.TFrame')
        conductivity.pack(fill='x',pady=(4,0))
        ttk.Label(conductivity,text='k override [W/(m·K)]',style='Card.TLabel').pack(side='left',padx=(0,5))
        self._cooling_k_entry=ttk.Entry(conductivity,textvariable=self._cooling_values['conductivity'],
            width=10,style='Compact.TEntry')
        self._cooling_k_entry.pack(side='right',fill='x',expand=True)
        self._cooling_k_entry.bind('<KeyRelease>',lambda event:self._cooling_input_changed())
        self._cooling_k_entry.bind('<Return>',lambda event:self._start_cooling_calculation())
        self._cooling_actions = ttk.Frame(self._heat_setup_actions,style='Card.TFrame')
        self._cooling_run=ttk.Button(self._cooling_actions,text='Calculate FEM',
            command=self._start_cooling_calculation,style='Run.TButton')
        self._cooling_run.pack(fill='x')
        _WorkbenchTooltip(self._cooling_run, 'Calculate temperature and deformation for all optics with an absorbed-power map.')
        plot_controls=self._heat_cooling_plot_controls=ttk.Frame(self._heat_element_group,style='Card.TFrame')
        self._cooling_export_surface=ttk.Button(plot_controls,text='Export ZX…',
            command=self._export_cooling_surface,style='Compact.TButton',state='disabled')
        _WorkbenchTooltip(self._cooling_export_surface,
            'Save the selected optic’s FEM surface height as a RayUI ZX profile. '
            'The uniform 150 × 150 grid uses millimetres for spacing and nanometres for height.')
        ttk.Label(plot_controls,text='Plot',style='Card.TLabel').pack(side='left',padx=(0,5))
        self._cooling_plot=ttk.Combobox(plot_controls,textvariable=self._cooling_values['plot'],
            width=22,state='readonly',style='Compact.TCombobox',
            values=('Overview','Temperature field','Thermoelastic displacement','Material properties'))
        self._cooling_plot.pack(side='left')
        self._cooling_plot.bind('<<ComboboxSelected>>',lambda event:self._draw_cooling())
        self._cooling_export_csv=ttk.Button(plot_controls,text='Export ASCII…',style='Compact.TButton',
            command=self._export_cooling_plot,state='disabled')
        self._cooling_export_csv.pack(side='left',padx=(8,0))
        self._cooling_export_surface.pack(side='left',padx=(5,0))
        self._result_cache_button(plot_controls, 'cooling').pack(side='left', padx=(5,0))
        _parameter_help(self._cooling_temp_entry,
            'Set the temperature on both long side faces. FEM uses endpoint property values outside the material '
            'data range. See the Material properties plot for the extrapolated intervals.')
        _parameter_help(self._cooling_k_entry,
            'Leave blank to use each material’s conductivity curve. A value sets a uniform k for all optics in the FEM.')
        notes=ttk.Frame(controls,style='Card.TFrame')
        notes.pack(fill='x',pady=(4,0))
        notes.columnconfigure(0,weight=1)
        for row,variable in enumerate((self._cooling_status,self._cooling_selection_hint)):
            label=ttk.Label(notes,textvariable=variable,style='Muted.TLabel',padding=(0,0,0,2),justify='left')
            label.grid(row=row,column=0,sticky='ew')
            label.bind('<Configure>',lambda event, w=label:w.configure(wraplength=max(200,event.width-20)))
            def show_note(*_, w=label, value=variable):
                w.grid() if value.get() else w.grid_remove()
            variable.trace_add('write',show_note)
            show_note()
        warning_row = ttk.Frame(parent,style='Card.TFrame')
        warning_row.pack(fill='x')
        warning_row.columnconfigure(0,weight=1)
        self._cooling_geometry_warning=self._build_optic_geometry_warning(warning_row)
        self._cooling_geometry_warning.grid(row=0,column=0,sticky='ew',padx=10)
        self._cooling_geometry_warning.grid_remove()
        self.plot_panels['cooling']=_WorkbenchPlotPanel(parent)

    def _cooling_optic_index(self):
        index=self._heat_elements.get(self._heat_values['element'].get(),{}).get('index')
        return index if index in self._cooling_optic_indices else None

    def _optic_profile_store(self):
        destination = self._settings_file.with_name('optic_profiles.json')
        saved = json.loads(destination.read_text(encoding='utf-8')) if destination.is_file() else {}
        if not isinstance(saved,dict) or not all(isinstance(profiles,dict) for profiles in saved.values()):
            raise ValueError(f'Invalid optic geometry settings in {destination}.')
        return destination,saved

    @staticmethod
    def _optic_profile_key(document, index):
        component = document['components'][index]
        optic = component['attributes'].get('uuid') or f"{index}:{component['type']}:{component['name']}"
        summary = document['summary']
        return rml_path_key(summary.get('original_path',summary['path'])),optic

    def _optic_profile_documents(self, document):
        summary = document['summary']
        path = summary.get('original_path',summary['path'])
        archive = getattr(self,'_beamline_archive',None)
        if archive and rml_path_key(path)==rml_path_key(archive[0]):
            path = archive[1]
        library = getattr(self,'_beamline_library',{})
        choice = getattr(self,'_beamline_group',None)
        group,_ = find_beamline_variant(library,path,choice.get() if choice is not None else '')
        documents = [(rml_path_key(path),document)]
        for variant in library.get(group,{}).values():
            if rml_path_key(variant)==documents[0][0]:
                continue
            try:
                documents.append((rml_path_key(variant),inspect_rml(variant)))
            except (OSError,ValueError,ET.ParseError):
                continue
        return documents

    def _optic_profile_targets(self, documents, index):
        path,document = documents[0]
        component = document['components'][index]
        _,optic = self._optic_profile_key(document,index)
        targets = {(path,optic):component}
        uuid = str(component['attributes'].get('uuid') or '').strip().casefold()
        if not uuid:
            return targets
        def matches(candidate):
            return [item for item in candidate['components']
                    if str(item['attributes'].get('uuid') or '').strip().casefold()==uuid]
        if len(matches(document)) != 1:
            return targets
        for path,variant in documents[1:]:
            candidates = matches(variant)
            if len(candidates)==1 and candidates[0]['type'].casefold()==component['type'].casefold():
                candidate = candidates[0]
                targets[path,candidate['attributes']['uuid']] = candidate
        return targets

    @staticmethod
    def _stored_optic_profile(saved, targets):
        local,*siblings = targets
        path,optic = local
        if optic in saved.get(path,{}):
            return saved[path][optic],None
        entries = [(p,saved.get(p,{}).get(key)) for p,key in siblings]
        shared = [(p,profile) for p,profile in entries if profile is not None]
        if not shared:
            return None,None
        source,profile = shared[0]
        if any(other!=profile for _,other in shared[1:]):
            raise ValueError('Matching variants contain different saved geometries. Choose a geometry and scope in Optic geometry.')
        return profile,Path(source).name

    def _save_optic_profile(self, destination, saved, targets, profile, share):
        keys = list(targets) if share else list(targets)[:1]
        if profile is not None:
            for path,key in keys:
                component = targets[path,key]
                _,bounds = self._optic_profile_aperture(component)
                try:
                    mechanical_profile(profile,bounds)
                except ValueError as error:
                    raise ValueError(f'{Path(path).name} · {component["name"]}: {error}') from error
        for path,key in keys:
            entries = saved.setdefault(path,{})
            if profile is not None:
                entries[key] = asdict(profile)
            elif not share and len(targets)>1:
                # Keep an explicit per-variant default so inheritance stays off.
                entries[key] = None
            else:
                entries.pop(key,None)
        _atomic_json(destination,saved)

    def _inspect_optic_profiles(self, document, indices):
        _,saved = self._optic_profile_store()
        documents = self._optic_profile_documents(document)
        profiles = {}
        errors = {}
        for index in indices:
            component = document['components'][index]
            try:
                targets = self._optic_profile_targets(documents,index)
                settings,_ = self._stored_optic_profile(saved,targets)
                if settings is None:
                    continue
                profile = OpticProfile(**settings)
                if profile.is_tee or len(targets)>1:
                    _,bounds = self._optic_profile_aperture(component)
                    mechanical_profile(profile,bounds)
            except (ValueError,TypeError,KeyError) as error:
                errors[index] = f'{component["name"]}: {error} Review Optic geometry.'
                continue
            profiles[str(index)] = settings
        return profiles,errors

    def _optic_profiles(self, document, indices):
        profiles,errors = self._inspect_optic_profiles(document,indices)
        if errors:
            raise ValueError(next(iter(errors.values())))
        return profiles

    def _optic_geometry_profile_report(self, document, indices):
        try:
            return self._inspect_optic_profiles(document,sorted(indices)),None
        except (OSError,ValueError,TypeError) as error:
            return ({},{}),str(error)

    @staticmethod
    def _optic_geometry_warning_content(document, indices, report):
        if not document or not indices:
            return '',()
        (profiles,errors),read_error = report
        if read_error is not None:
            return f'Cannot check saved optic geometry. {read_error}',()
        missing = [i for i in sorted(indices) if str(i) not in profiles and i not in errors]
        lines = []
        if missing:
            lines.append('FEM uses RML-based cuboid approximations. Select an optic to set its geometry.')
        lines.extend(errors[i] for i in sorted(indices) if i in errors)
        links = tuple((i,document['components'][i]['name']) for i in sorted(indices)
                      if i in missing or i in errors)
        return '\n'.join(lines),links

    @staticmethod
    def _build_optic_geometry_warning(parent, wraplength=None):
        notice=ttk.Frame(parent,style='GeometryWarning.TFrame',padding=(8,4))
        label=notice.message=ttk.Label(notice,style='GeometryWarning.TLabel',justify='left')
        label.pack(fill='x')
        if wraplength is None:
            label.bind('<Configure>',lambda event:label.configure(wraplength=max(150,event.width)))
        else:
            label.configure(wraplength=wraplength)
        notice.links=ttk.Frame(notice,style='GeometryWarning.TFrame')
        notice.buttons=[]
        notice.content=None
        notice.links.bind('<Configure>',lambda _event:_flow_workbench_buttons(notice.links,notice.buttons))
        return notice

    def _set_optic_geometry_warning(self, notice, document, indices, report, on_saved=None):
        message,links = self._optic_geometry_warning_content(document,indices,report)
        if notice.content != (message,links):
            notice.content = (message,links)
            notice.message.configure(text=message)
            for button in notice.buttons:
                button.destroy()
            notice.buttons.clear()
            for index,name in links:
                button = ttk.Button(notice.links,text=name,style='GeometryWarning.TButton',cursor='hand2',
                                    state='disabled' if self.busy or self._cooling_running else 'normal')
                button.configure(command=lambda i=index,w=button:self._configure_optic_profile(
                    i,anchor=w,on_saved=on_saved))
                button.bind('<Return>',lambda _event,w=button:w.invoke())
                notice.buttons.append(button)
            if links:
                notice.links.pack(fill='x',pady=(4,0))
                _flow_workbench_buttons(notice.links,notice.buttons)
            else:
                notice.links.pack_forget()
        notice.grid() if message else notice.grid_remove()

    def _bind_optic_geometry_selection(self, notice, document, flags):
        report = self._optic_geometry_profile_report(document,flags)
        def refresh(*_):
            selection = {index for index,value in flags.items() if value.get()}
            self._set_optic_geometry_warning(notice,document,selection,report,on_saved=reload)
        def reload():
            nonlocal report
            report = self._optic_geometry_profile_report(document,flags)
            refresh()
        for value in flags.values():
            value.trace_add('write',refresh)
        refresh()

    def _refresh_optic_geometry_warnings(self):
        if not hasattr(self,'_thermal_geometry_warning'):
            return
        document = self._scan_rml_document()
        comparison = self.thermal_selection if document and self.thermal_input_hash==document['rml_sha256'] else set()
        cooling = (set(self._cooling_items or self._cooling_optic_indices)
                   if document and document is self._heat_document else set())
        indices = comparison | cooling
        report = self._optic_geometry_profile_report(document,indices) if indices else (({},{}),None)
        for notice,selected in ((self._thermal_geometry_warning,comparison),(self._cooling_geometry_warning,cooling)):
            self._set_optic_geometry_warning(notice,document,selected,report)

    @staticmethod
    def _optic_profile_aperture(component):
        parameters = _layout_parameters(component)
        sizes = [_layout_scalar(parameters,name,length=True) for name in ('totalWidth','totalLength')]
        bounds = [(-size/2.,size/2.) if size and size>0. else (math.nan,math.nan) for size in sizes]
        return sizes,bounds

    def _refresh_cooling_profile_menu(self):
        menu = self._cooling_profile_menu
        menu.delete(0,'end')
        document = self._heat_document
        for label,optic in self._heat_elements.items():
            if optic['kind'] in _HEAT_REFLECTORS:
                menu.add_command(label=label,command=lambda index=optic['index']:
                                 self._configure_optic_profile(index,document=document))

    def _configure_optic_profile(self, index, *, document=None, anchor=None, on_saved=None):
        if document is None:
            document = self._scan_rml_document()
        if not document or not 0 <= index < len(document['components']) or self.busy or self._cooling_running:
            return
        anchor = self._cooling_profile_button if anchor is None else anchor
        parent = anchor.winfo_toplevel()
        component = document['components'][index]
        apertures,optical_bounds = self._optic_profile_aperture(component)
        try:
            _,saved = self._optic_profile_store()
            targets = self._optic_profile_targets(self._optic_profile_documents(document),index)
            automatic,_ = mechanical_profile(None,optical_bounds)
        except (OSError,ValueError,TypeError) as error:
            messagebox.showerror('Optic geometry',str(error),parent=parent)
            return
        scope_note = ''
        try:
            stored,inherited = self._stored_optic_profile(saved,targets)
            selected = asdict(OpticProfile(**stored)) if stored is not None else asdict(automatic)
            if inherited:
                scope_note = f'Loaded geometry from {inherited}.'
        except (ValueError,TypeError) as error:
            stored = None
            scope_note = str(error)
            selected = asdict(automatic)

        previous_grab = parent.grab_current()
        popup=tk.Toplevel(parent)
        popup.withdraw()
        popup.title(f'Optic geometry · {component["name"]}')
        popup.transient(parent)
        frame=_scroll_dialog(popup)
        ttk.Label(frame,text=f'{document["summary"]["filename"]} · Optical area {apertures[0]:g} × {apertures[1]:g} mm',
                  style='Card.TLabel').grid(row=0,column=0,columnspan=3,sticky='w')
        kind=tk.StringVar(popup,value={'cuboid':'Cuboid','tee':'T-profile'}[selected['kind']] if stored else 'RML default')
        selector=ttk.Combobox(frame,textvariable=kind,state='readonly',values=('RML default','Cuboid','T-profile'))
        selector.grid(row=1,column=0,columnspan=2,sticky='w',pady=(8,4))
        local_path,local_key = next(iter(targets))
        local = saved.get(local_path,{})
        local_override = local_key in local and (local[local_key] is None or any(
            saved[path][key] != local[local_key] for path,key in list(targets)[1:]
            if key in saved.get(path,{})))
        share = tk.BooleanVar(popup,value=len(targets)>1 and not local_override)
        scale_factor = popup.winfo_fpixels('1i')/96.
        sketch=tk.Canvas(frame,width=round(302*scale_factor),height=round(228*scale_factor),background=paint.PANEL,highlightthickness=0)
        sketch.grid(row=2,column=2,rowspan=5,padx=(20,0),sticky='n')
        dimensions={}
        entries={}
        for row,(key,label) in enumerate((
                ('width_mm','B  Overall width [mm]'),('length_mm','L  Length [mm]'),('height_mm','H  Total height [mm]'),
                ('web_width_mm','b  Active-face width [mm]'),('flange_thickness_mm','t  Flange thickness [mm]')),2):
            fallback = automatic.width_mm if key=='web_width_mm' else .35*automatic.height_mm
            variable=dimensions[key]=tk.StringVar(popup,value=f'{selected.get(key) or fallback:g}')
            ttk.Label(frame,text=label,style='Card.TLabel').grid(row=row,column=0,sticky='w',pady=3)
            entry=entries[key]=ttk.Entry(frame,textvariable=variable,width=11)
            entry.grid(row=row,column=1,sticky='w',padx=(10,0))
        geometry_note=tk.StringVar(popup)
        ttk.Label(frame,textvariable=geometry_note,style='Muted.TLabel',wraplength=_dialog_px(popup,550)).grid(
            row=7,column=0,columnspan=3,sticky='w',pady=(8,4))
        error_text=tk.StringVar(popup)
        ttk.Label(frame,textvariable=error_text,style='Muted.TLabel',wraplength=_dialog_px(popup,550)).grid(
            row=8,column=0,columnspan=3,sticky='w')
        if len(targets)>1:
            box=ttk.Checkbutton(frame,text=f'Apply to all {len(targets)} matching variants',variable=share)
            box.grid(row=9,column=0,columnspan=3,sticky='w',pady=(4,0))
            _WorkbenchTooltip(box,'Save or reset the geometry for matching element UUIDs in this beamline group.')
        if scope_note:
            ttk.Label(frame,text=scope_note,style='Muted.TLabel',wraplength=_dialog_px(popup,550)).grid(
                row=10,column=0,columnspan=3,sticky='w',pady=(4,0))

        def custom_profile():
            shape = 'tee' if kind.get()=='T-profile' else 'cuboid'
            keys = dimensions if shape=='tee' else ('width_mm','length_mm','height_mm')
            values = {key:float(dimensions[key].get().replace(',','.')) for key in keys}
            return OpticProfile(kind=shape,**values)

        def draw(*_):
            form = kind.get()
            tee = form=='T-profile'
            for key,entry in entries.items():
                enabled = form!='RML default' and (tee or key not in ('web_width_mm','flange_thickness_mm'))
                entry.configure(state='normal' if enabled else 'disabled')
            geometry_note.set('Blue edges mark the cooled web faces. The lower flange wings are for clamping.' if tee else
                              'Blue edges mark the two coolant-contact faces along length L.')
            try:
                profile = automatic if form=='RML default' else custom_profile()
            except ValueError as error:
                error_text.set(str(error))
                return
            try:
                mechanical_profile(profile,optical_bounds)
            except ValueError as error:
                error_text.set(str(error))
            else:
                error_text.set('')
            scale = min(158./profile.width_mm,104./profile.height_mm)
            top = profile.height_mm/2.
            def point(x,z):
                return 146+scale*x,66+scale*(top-z)
            sketch.delete('all')
            outline = [coordinate for pair in profile.section_outline_mm() for coordinate in point(*pair)]
            sketch.create_polygon(outline,fill=paint.HOVER,outline=paint.MUTED,width=2)
            left,y_top = point(-profile.width_mm/2.,top)
            right,y_bottom = point(profile.width_mm/2.,-top)
            _,y_shoulder = point(0.,profile.shoulder_mm if tee else top)
            half_face = profile.active_width_mm/2.
            x_left,x_right = optical_bounds[0]
            color = paint.GREEN if -half_face<=x_left and x_right<=half_face else paint.AMBER
            sketch.create_line(*point(max(-half_face,x_left),top),*point(min(half_face,x_right),top),fill=color,width=3)
            for x in (-half_face,half_face):
                sketch.create_line(*point(x,top),*point(x,profile.shoulder_mm if tee else -top),fill=paint.BLUE,width=3)
            def dimension(x0,y0,x1,y1,label,x,y):
                sketch.create_line(x0,y0,x1,y1,arrow='both',fill=paint.MUTED)
                sketch.create_text(x,y,text=label,fill=paint.INK)
            sketch.create_line(62,20,78,20,fill=color,width=3)
            sketch.create_text(85,20,text='Active area (RML)',anchor='w',fill=paint.INK)
            dimension(left-19,y_top,left-19,y_bottom,'H',left-33,(y_top+y_bottom)/2.)
            if tee:
                web_left,_ = point(-half_face,top)
                web_right,_ = point(half_face,top)
                dimension(web_left,51,web_right,51,'b',146,42)
                dimension(right+19,y_shoulder,right+19,y_bottom,'t',right+32,(y_shoulder+y_bottom)/2.)
            dimension(left,y_bottom+13,right,y_bottom+13,'B',146,y_bottom+25)
            sketch.create_text(146,214,text='L along the beam',fill=paint.MUTED)
            sketch.scale('all',0,0,scale_factor,scale_factor)

        def close():
            popup.destroy()
            if previous_grab is not None and previous_grab.winfo_exists() and previous_grab.winfo_viewable():
                previous_grab.grab_set()
            if anchor.winfo_exists() and anchor.winfo_viewable():
                anchor.focus_set()

        def apply():
            if self.busy or self._cooling_running:
                return
            try:
                destination,saved = self._optic_profile_store()
                profile = None if kind.get()=='RML default' else custom_profile()
                self._save_optic_profile(destination,saved,targets,profile,share.get())
            except (OSError,ValueError,TypeError) as error:
                error_text.set(str(error))
                return
            close()
            self._cooling_input_changed((index,))
            self._refresh_optic_geometry_warnings()
            if on_saved is not None:
                on_saved()
            self.status.set(f'FEM geometry saved for {component["name"]}.')

        def update_form(*_):
            default_width = f'{automatic.width_mm:g}'
            if (kind.get()=='T-profile' and not stored
                    and dimensions['width_mm'].get()==dimensions['web_width_mm'].get()==default_width):
                dimensions['width_mm'].set(f'{1.5*automatic.width_mm:g}')
            draw()

        kind.trace_add('write',update_form)
        for value in dimensions.values():
            value.trace_add('write',draw)
        draw()
        ttk.Button(frame,text='Cancel',command=close).grid(row=11,column=0,sticky='w',pady=(8,0))
        ttk.Button(frame,text='Save geometry',style='Primary.TButton',command=apply).grid(
            row=11,column=2,sticky='e',pady=(8,0))
        popup.bind('<Escape>',lambda _:close())
        popup.protocol('WM_DELETE_WINDOW',close)
        _show_workbench_anchored_dialog(popup,anchor)

    def _cooling_material_changed(self, _event):
        index=self._cooling_optic_index()
        material=self._cooling_material.get()
        if index is not None and material in THERMAL_MATERIALS:
            materials=self._thermal_materials.setdefault(self._heat_document['rml_sha256'], {})
            if materials.get(index, 'Si') != material:
                materials[index]=material
                self._cooling_input_changed((index,))

    def _cooling_parameters(self):
        temperature=float(self._cooling_values['temperature'].get())
        text=self._cooling_values['conductivity'].get().strip()
        conductivity=float(text) if text else None
        _validate_cooling_inputs(temperature, conductivity)
        return temperature,conductivity

    def _cooling_input_changed(self, indices=None):
        if indices is None:
            self._cooling_results.clear()
            self._cooling_errors.clear()
        else:
            for index in indices:
                self._cooling_results.pop(index,None)
                self._cooling_errors.pop(index,None)
        if not self._cooling_results:
            self._cooling_result_path=None
        if self._cooling_items:
            self._cooling_status.set('Cooling inputs changed. Recalculate the FEM to update temperature and deformation.')
        self._draw_cooling()

    def _eligible_cooling_items(self):
        if not self._heat_result:
            return []
        optics=[m for m in self._heat_result.get('maps',())
            if m.get('element',{}).get('kind') in ('mirror','grating','crystal')
            and 'absorbed' in m.get('watts',{})]
        by_index = {m['element']['index']:m for m in optics}
        return [by_index[element['index']] for element in _cooling_optics([m['element'] for m in optics])]

    def _refresh_cooling_maps(self):
        self._cooling_results.clear()
        self._cooling_errors.clear()
        self._cooling_result_path=None
        self._cooling_items={item['element']['index']:item for item in self._eligible_cooling_items()}
        if self._cooling_items:
            count=len(self._cooling_items)
            self._cooling_status.set(f'Absorbed power ready for {count} FEM {"optic" if count==1 else "optics"}. '
                                     'Choose the substrates and coolant temperature, then calculate.')
        elif self._heat_result:
            self._cooling_status.set('This run has no absorbed power maps for eligible mirrors, gratings or crystals.')
        else:
            self._cooling_status.set('Calculate absorbed power first to supply the FEM heat maps.')
        self._refresh_optic_geometry_warnings()

    def _start_cooling_calculation(self):
        if self._cooling_running:
            return
        if self.busy:
            self._cooling_status.set('Wait for the current beamline calculation to finish before starting Cooling FEM.')
            return
        if 'cooling' in self._fresh_results:
            try:
                self._cooling_parameters()
            except ValueError as error:
                self._cooling_status.set(str(error))
                return
            self._start_heatload(for_cooling=True)
            return
        if not self._cooling_items:
            return
        try:
            temperature,conductivity=self._cooling_parameters()
            # Do not silently combine a new heatload setting with an older map.
            _,output,stamp=self._heatload_request()
            if stamp!=self._heat_result.get('cache_key'):
                raise ValueError('Operating point or source inputs changed. Recalculate absorbed power before running the FEM.')
            materials=self._thermal_materials.get(self._heat_document['rml_sha256'],{})
            profiles=self._optic_profiles(self._heat_document,self._cooling_items)
            cfg=self._raw_config()
            jobs=[(index,materials.get(index,'Si'),dict(_preview_copy.deepcopy(item),
                   mechanical_profile=profiles.get(str(index)))) for index,item in self._cooling_items.items()]
            document = self._heat_document
            cooling_metadata = dict(beamline=document,rml_sha256=document['rml_sha256'],
                energy_eV=self._heat_result['energy_eV'],c_factor=self._heat_result.get('c_factor'),
                coolant_c=temperature,conductivity_override_W_mK=conductivity,controls=self._heat_result.get('controls'))
            attach_result_rml(cooling_metadata,document['summary']['path'])
        except (OSError,ValueError,TypeError,KeyError) as error:
            self._cooling_status.set(str(error))
            return
        self._cooling_results.clear()
        self._cooling_errors.clear()
        self._cooling_result_path=None
        self._cooling_running=True
        self._cooling_input_result=self._heat_result
        self._sync_activity()
        self._draw_cooling()
        self._cooling_status.set(f'3D steady FEM running for {len(jobs)} optical element(s) · coolant {temperature:g} °C…')
        def worker():
            try:
                def solve(job):
                    _,material,item=job
                    try:
                        return _cooling_fem(item,temperature,conductivity,material=material),None
                    except (ValueError,RuntimeError) as error:
                        return None,str(error)

                results,errors={},{}
                for done,(job,(result,error),count) in enumerate(_steady_cooling_tasks(jobs,cfg,solve),1):
                    index,_,item=job
                    if error is None:
                        results[index]=result
                    else:
                        errors[index]=error
                    name=item['element']['name']
                    self.queue.put(('cooling_progress',
                        f'Cooling FEM · {done}/{len(jobs)} · {name} · {count} worker(s)'))
                path=save_error=None
                if results:
                    run = output/('run_'+_gui_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                    try:
                        path=save_cooling_result(run,cooling_metadata,results,errors)
                    except (OSError,ValueError,TypeError) as error:
                        save_error=str(error)
                self.queue.put(('cooling_done',(results,errors,path,save_error)))
            except Exception as error:
                self.queue.put(('cooling_error',str(error)))
        threading.Thread(target=worker,name='cooling-fem',daemon=True).start()

    def _finish_cooling_calculation(self,results=None,errors=None,error=None,*,path=None,save_error=None):
        self._cooling_running=False
        current=self._heat_result is self._cooling_input_result
        self._cooling_input_result=None
        self._sync_activity()
        if not current:
            self._refresh_cooling_maps()
            self._draw_cooling()
            return
        if error:
            self._cooling_status.set('Cooling FEM failed: '+error)
            return
        self._cooling_results=results or {}
        self._cooling_errors=errors or {}
        self._cooling_result_path=path
        unavailable=f' · {len(self._cooling_errors)} unavailable. Select the affected optic for details.' if self._cooling_errors else ''
        if self._cooling_results:
            maximum=max(r['peak_temperature_c'] for r in self._cooling_results.values())
            maximum_u=max(r['max_displacement_um'] for r in self._cooling_results.values())
            extrapolated=sum(bool(r['extrapolated_intervals_c']) for r in self._cooling_results.values())
            extension=f' · Extrapolated material properties on {extrapolated} optic(s)' if extrapolated else ''
            warning=(' · WARNING: above 60 °C operating range' if maximum>60. else '')
            self._cooling_status.set(f"FEM complete · {len(self._cooling_results)} optic(s) · "
                f"highest temperature {maximum:.3f} °C · max displacement {maximum_u:.3g} µm"
                f"{extension}{warning}{unavailable}")
        elif self._cooling_errors:
            self._cooling_status.set('Cooling FEM could not calculate the selected beamline. '+next(iter(self._cooling_errors.values())))
        if save_error:
            self._cooling_status.set(self._cooling_status.get()+' · Could not save result: '+save_error)
        if path:
            self._event_log('Cooling FEM saved: '+path)
            if self.right_tabs.select()==str(self.tabs['history']):
                self._refresh_history()
        self._draw_cooling()

    def _draw_cooling(self):
        self.dirty['cooling']=True
        self._sync_cooling_surface_export()
        self._render_current()

    def _sync_cooling_surface_export(self):
        index = self._cooling_optic_index()
        available = not self._cooling_running and index in self._cooling_results
        self._cooling_export_surface.configure(state='normal' if available else 'disabled')
        properties = index is not None and self._cooling_values['plot'].get()=='Material properties'
        self._cooling_export_csv.configure(state='normal' if available or properties else 'disabled')

    def _export_cooling_plot(self):
        result = self._cooling_results.get(self._cooling_optic_index())
        name = result['element']['name'] if result else self._cooling_material.get()
        view = self._cooling_values['plot'].get()
        self._export_current_plot_data('cooling',f'{_safe_stem(name+"_"+view.lower())}.txt')

    def _export_cooling_surface(self):
        index = self._cooling_optic_index()
        result = self._cooling_results.get(index)
        if self._cooling_running or result is None:
            return
        element = result['element']
        suffix = '.txt_rayansys_zx'
        path = ask_save_file(parent=self.root,title='Export RayUI surface profile',
            defaultextension=suffix,initialfile=_safe_stem(element['name']) + suffix,
            filetypes=[('RayUI ZX surface profile','*'+suffix),('All files','*')])
        if not path:
            return
        try:
            nominal = ('plane',)
            if element['kind']=='mirror':
                component = self._heat_document['components'][index]
                nominal = _heat_mirror_surface(dict(element,parameters=_layout_parameters(component)))
            export_rayui_surface(path,*_thermal_face_height(result,nominal))
        except (OSError,ValueError) as error:
            messagebox.showerror('Export surface',str(error),parent=self.root)
        else:
            self.status.set('RayUI surface exported: '+Path(path).name)

    def _accept_thermal_result(self,bundle,path,preview_state=None):
        previous_metadata = (self._thermal_result or {}).get('metadata',{})
        same_path = self._thermal_result_path == str(path)
        previous = previous_metadata.get('transient_preview') if same_path else None
        self._thermal_result = bundle
        self._thermal_result_path = str(path)
        metadata = bundle['metadata']
        live = metadata.get('transient_preview')
        points = metadata.get('thermal_points')
        self._thermal_detail_points = {}
        self._thermal_detail_row.pack_forget()
        if live:
            live['state'] = preview_state or live.get('state','partial')
            choices = transient_preview_views(live)
            if previous and self._thermal_view.get()==transient_preview_views(previous)[0]:
                self._thermal_view.set(choices[0])
        elif metadata.get('transient_scan'):
            choices = transient_views(metadata['transient_scan'])
            saved_view = {
                TRANSIENT_PREVIEW_VIEWS['Heatload']: POWER_FOOTPRINTS_VIEW,
                TRANSIENT_PREVIEW_VIEWS['Transient conduction']: TEMPERATURE_HOTSPOT_VIEW,
            }.get(self._thermal_view.get())
            if saved_view in choices:
                self._thermal_view.set(saved_view)
        elif points:
            if self._is_partial_result(bundle):
                metadata['preview_state'] = preview_state or metadata.get('preview_state','partial')
            for point in points:
                harmonic = point.get('harmonic')
                label = f"{point['energy']} eV" + (f' · H{harmonic}' if harmonic else '')
                self._thermal_detail_points[label] = point
            labels = tuple(self._thermal_detail_points)
            self._thermal_detail_selector.configure(values=labels)
            if self._thermal_detail.get() not in labels:
                self._thermal_detail.set(labels[0])
            self._thermal_detail_row.pack(side='left')
            choices = (*COMPARISON_VIEWS, _FOOTPRINT_VIEW, _WEIGHTED_FOOTPRINT_VIEW)
            if points[0].get('bragg'):
                choices = (*choices, BRAGG_LOAD_VIEW)
            if not previous_metadata.get('thermal_points'):
                self._thermal_view.set(COMPARISON_OVERVIEW)
        else:
            point = metadata['experiment_point']
            choices = (_FOOTPRINT_VIEW,_WEIGHTED_FOOTPRINT_VIEW) if point['footprint'].get('weighted_hits') else (_FOOTPRINT_VIEW,)
            if point.get('bragg'):
                choices=(*choices,BRAGG_LOAD_VIEW)
        self._thermal_plot_selector.configure(values=choices)
        if self._thermal_view.get() not in choices:
            self._thermal_view.set(choices[0])
        self.dirty['thermal_compare'] = True
        if not preview_state or not same_path:
            self._heat_result_view.set('thermal_compare')
            self.right_tabs.select(self.tabs['heatload'])
            self._show_heatload_view()
        else:
            self._render_current()
        self._sync_activity()

    def _show_thermal_point(self, _event):
        if self._thermal_view.get() in COMPARISON_VIEWS:
            self._thermal_view.set(_FOOTPRINT_VIEW)
        self._draw_thermal_comparison()

    def _draw_thermal_comparison(self):
        self.dirty['thermal_compare'] = True
        self._render_current()

    def _render_cooling(self):
        index=self._cooling_optic_index()
        result=self._cooling_results.get(index)
        error=self._cooling_errors.get(index)
        materials=self._thermal_materials.get((self._heat_document or {}).get('rml_sha256'),{})
        material=materials.get(index,'Si')
        self._cooling_material.set(material if index is not None else '')
        self._cooling_material_editor.configure(state='readonly' if index is not None
            and not self.busy and not self._cooling_running else 'disabled')
        self._cooling_profile_button.configure(state='normal' if self._cooling_profile_menu.index('end') is not None
            and not self.busy and not self._cooling_running else 'disabled')
        if index is None:
            self._cooling_selection_hint.set('Choose a mirror, grating or crystal supported by the FEM.')
        else:
            properties=THERMAL_MATERIALS[result['material'] if result else material]
            low,high=properties.temperature_range_c
            detail=f'{properties.label} · material data from {low:g} to {high:g} °C'
            if result and result['extrapolated_intervals_c']:
                intervals=', '.join(f'{a:.2f} to {b:.2f} °C' for a,b in result['extrapolated_intervals_c'])
                detail += f' · Extrapolated over {intervals}'
            self._cooling_selection_hint.set(error or detail)
        mode=self._cooling_values['plot'].get() or 'Overview'
        if index is None and mode == 'Material properties':
            mode='Overview'
        rendered=self.plot_panels['cooling'].redraw(
            lambda figure,_:create_cooling_figure(result,mode,figure=figure,material=material,error=error),
            (id(result),index,mode,material,error))
        self.dirty['cooling']=not rendered
        if not rendered and not getattr(self,'_plot_retry_job',None):
            self._plot_retry_job=self.root.after(160,self._retry_plot_draw)

    def _refresh_heatload_document(self):
        document = self._scan_rml_document()
        identity = (document or {}).get('rml_sha256')
        previous = self._heat_document or {}
        pending = getattr(self,'_pending_front_settings',{})
        self._pending_front_settings = {}
        if (identity == previous.get('rml_sha256') and
                (document or {}).get('summary',{}).get('path') == previous.get('summary',{}).get('path')):
            return
        current_summary = (document or {}).get('summary',{})
        previous_summary = previous.get('summary',{})
        same_file = bool(document and previous and
                         current_summary.get('original_path',current_summary.get('path')) ==
                         previous_summary.get('original_path',previous_summary.get('path')))
        if same_file and previous['rml_sha256'] in self._thermal_materials:
            self._thermal_materials.setdefault(identity,self._thermal_materials[previous['rml_sha256']].copy())
        previous_label = self._heat_values['element'].get()
        old_front = self._heat_front
        jaw_edits = {}
        if same_file and old_front:
            for dim in ('width_mm','height_mm'):
                entered = self._heat_values['front_'+dim].get().strip()
                try:
                    if entered and not math.isclose(float(entered), old_front[dim], rel_tol=1.e-12, abs_tol=1.e-14):
                        jaw_edits[dim] = entered
                except ValueError:
                    pass
        keep = {}
        if same_file:
            try:
                for key,value in heatload_operating_defaults(previous).items():
                    if key in self._heat_values:
                        entered = self._heat_values[key].get().strip()
                        if entered != _heat_setting_text(key,value):
                            keep[key] = entered
            except (TypeError,ValueError,KeyError):
                pass
        self._heat_document = document
        self._heat_result = None
        self._cooling_optic_indices = set()
        self._refresh_cooling_maps()
        self._heat_result_path = None
        self._heat_error = None
        self._heat_elements = {}
        self._transport_source = None
        self._heat_front = _front_aperture(document) if document else None
        suspended = self._suspend
        self._suspend = True
        try:
            same_jaws = self._heat_front and old_front and all(
                self._heat_front[k]==old_front[k] for k in ('name','kind'))
            for key in ('width_mm','height_mm'):
                value = ''
                if self._heat_front:
                    value = repr(float(self._heat_front[key]))
                    if same_jaws:
                        value = jaw_edits.get(key,value)
                    value = pending.get(key,value)
                self._heat_values['front_'+key].set(value)
        finally:
            self._suspend = suspended
        self._heat_aperture_label.set(
            self._heat_front['name']+' · full clear entrance opening' if self._heat_front else
            'No adjustable entrance aperture in this beamline')
        if not same_file:
            self._heat_retune.set(False)
            self._heat_values['source_setting'].set(_HEAT_TUNE_ENERGY)
        if document is not None:
            try:
                defaults = heatload_operating_defaults(document)
                self._transport_source = source_radiation_parameters(document)
                for key in ('energy_eV','c_factor','k','harmonic','current_mA'):
                    value = defaults[key]
                    self._heat_values[key].set(keep.get(key,_heat_setting_text(key,value)))
                if not same_file:
                    self._thermal_energy.set(_heat_setting_text('energy_eV',defaults['energy_eV']))
                    self._thermal_c.set('Bragg auto' if _heat_ml_pair(document)
                                        else _heat_setting_text('c_factor',defaults['c_factor']))
                if _heat_ml_pair(document) is not None:
                    self._heat_values['c_factor'].set('ML auto')
                elif self._heat_values['c_factor'].get()=='ML auto':
                    self._heat_values['c_factor'].set(format(defaults['c_factor'],'.10g') if defaults['c_factor'] else '')
                elements = heatload_elements(document)
                self._cooling_optic_indices = {optic['index'] for optic in _cooling_optics(elements)}
                labels = [f'{item["name"]} · {item["type"]}' + (' · experiment' if item.get('experiment') else '')
                          for item in elements]
                self._heat_elements = {
                    label if labels.count(label)==1 else f'{label} ({item["index"]+1})':item
                    for label,item in zip(labels,elements)}
                self._heat_status.set('Broadband source from the RML magnet and electron beam parameters. Each aperture clips the transported rays.')
                if _heat_ml_pair(document) is not None:
                    self._heat_status.set('ML-PGM · Enter the monochromator energy. The premirror and grating are aligned to their common first-order Bragg band.')
                if defaults.get('k_default_note') and self._heat_values['source_setting'].get()==_HEAT_INDEPENDENT and 'k' not in keep:
                    self._heat_status.set(self._heat_status.get()+' '+defaults['k_default_note'])
                self._heat_caption.set(document['summary']['filename'])
            except (ValueError,KeyError,TypeError) as error:
                self._heat_status.set(str(error))
        else:
            self._heat_status.set('Select an input RML in Files.')
            self._heat_caption.set('Broadband power at a fixed beamline setting')
        self._refresh_cooling_profile_menu()
        self._heat_editors['element'].configure(values=list(self._heat_elements))
        selection=previous_label if previous_label in self._heat_elements else next(iter(self._heat_elements),'')
        if self._heat_result_view.get()=='cooling' and self._heat_elements.get(selection,{}).get('index') not in self._cooling_optic_indices:
            selection=next((label for label,optic in self._heat_elements.items()
                            if optic['index'] in self._cooling_optic_indices),selection)
        self._heat_values['element'].set(selection)
        self._preview_transport_tuning()
        self._heatload_element_changed()
        self._broadband_changed()
        self._refresh_optic_geometry_warnings()

    def _heat_adopt_sideview(self):
        try:
            if self._heat_values['source_setting'].get() != _HEAT_TUNE_K:
                energy = float(self.sideview_trace_energy.get())
                if not math.isfinite(energy) or energy <= 0.:
                    raise ValueError('Set a positive diagnostic energy in SideView.')
                self._heat_values['energy_eV'].set(format(energy,'.10g'))
            if self._heat_document['pgm_controls']['pgm_available'] and _heat_ml_pair(self._heat_document) is None:
                cff = float(self.sideview_trace_c.get())
                if not math.isfinite(cff) or cff <= 1.:
                    raise ValueError('Set c > 1 in SideView.')
                self._heat_values['c_factor'].set(format(cff,'.10g'))
            self._heatload_input_changed()
        except (ValueError,TypeError,KeyError) as error:
            self._heat_status.set(str(error))

    def _heatload_input_changed(self):
        self._preview_transport_tuning()
        if self._heat_result:
            self._heat_status.set('Inputs edited. Calculate again to update both Heatload and Broadband.')
        self._sync_heatload_controls()

    def _heatload_element_changed(self):
        element = self._heat_elements.get(self._heat_values['element'].get())
        current = self._heat_values['quantity'].get()
        options = list(element['quantities']) if element else []
        item = self._displayed_heatload_map()
        if item is not None and 'watts' in item:
            options = [q for q in options if q in item['watts']]
        labels = {key:_HEAT_QUANTITIES[key].replace(' power density','') for key in options}
        if current not in labels.values():
            default = 'absorbed' if 'absorbed' in options else 'incident'
            self._heat_values['quantity'].set(labels.get(default,''))
        self._heat_quantity_by_label = {label:key for key,label in labels.items()}
        self._heat_editors['quantity'].configure(values=list(self._heat_quantity_by_label))
        self.dirty['cooling'] = True
        self._draw_heatload()

    def _displayed_heatload_map(self):
        selected = self._heat_elements.get(self._heat_values['element'].get())
        if not (selected and self._heat_result):
            return None
        return next((item for item in self._heat_result['maps']
                     if item['element']['index']==selected['index']),None)

    def _sync_heatload_controls(self):
        if not hasattr(self,'heatload_run_button'):
            return
        enabled = bool(self._heat_document and self._scan_rml_document() and
                       not self.busy and not getattr(self,'_cooling_running',False))
        metadata = (self._heat_document or {}).get('pgm_controls',{})
        undulator = bool(self._transport_source and self._transport_source['kind']=='undulator')
        for button in (self._scan_aperture_button, self._source_aperture_button):
            button.configure(state='normal' if enabled and self._heat_front else 'disabled')
        mode = self._heat_values['source_setting'].get()
        manual_c = bool(enabled and metadata.get('pgm_available') and _heat_ml_pair(self._heat_document) is None)
        has_crystals = any(_heat_kind(comp,i)=='crystal' for i,comp in
                           enumerate((self._heat_document or {}).get('components', ())))
        count = _HEAT_COUNTS.get(self._heat_sampling.get())
        for widgets in self._transport_widgets:
            tuning = widgets['tuning_button']
            tuning.configure(state='normal' if undulator else 'disabled')
            tuning.summary.pack(fill='x', pady=(2,0)) if undulator else tuning.summary.pack_forget()
            widgets['sample_count'].configure(text=f'{count:,} start rays' if count else '')
            for key, condition in (('energy_eV',not undulator or mode != _HEAT_TUNE_K),
                    ('current_mA',True),('c_factor',manual_c),
                    ('k',undulator and mode != _HEAT_TUNE_ENERGY),
                    ('front_width_mm',self._heat_front),('front_height_mm',self._heat_front),
                    ('exit_slit_height_mm',self._pgm_controls.get('exit_slit_name')),
                    ('crystals',has_crystals),('sideview',not undulator or mode!=_HEAT_TUNE_K or manual_c)):
                widgets[key].configure(state='normal' if enabled and condition else 'disabled')
            for key, condition in (('sampling',True),('source_setting',undulator),('harmonic',undulator)):
                widgets[key].configure(state='readonly' if enabled and condition else 'disabled')
            use_energy = not undulator or mode != _HEAT_TUNE_K
            label = 'Use SideView c' if manual_c and not use_energy else ('Use SideView E / c' if manual_c else 'Use SideView E')
            widgets['sideview'].configure(text=label)
        for editor in (*self._thermal_aperture_editors,*self._scan_aperture_editors):
            editor.configure(state='normal' if enabled and self._heat_front else 'disabled')
        self.heatload_run_button.configure(state='normal' if enabled and self._heat_elements else 'disabled')
        stopping = self.busy and self._worker_kind=='heatload' and not self.cancel_requested
        self._heat_stop_button.configure(state='normal' if stopping else 'disabled')
        if stopping:
            if not self._heat_stop_button.winfo_manager():
                self._heat_stop_button.pack(fill='x',after=self.heatload_run_button,pady=(4,0))
        else:
            self._heat_stop_button.pack_forget()
        if hasattr(self,'_bb_run'):
            self._bb_run.configure(state='normal' if enabled else 'disabled')
            self._bb_stop.configure(state='normal' if stopping else 'disabled')
            target = _broadband_refinement_level(self._heat_result or {})
            self._bb_refine.configure(text=f'Refine → {target}' if target else 'Refine',
                                      state='normal' if enabled and target else 'disabled')
            self._bb_refine._workbench_tooltip.text = (
                f'Recalculate the displayed operating point with {_HEAT_COUNTS[target]:,} start rays.'
                if target else 'Refine requires a complete result below the highest sampling level.')
        fem_running = self._cooling_running
        self._cooling_run.configure(state='normal' if enabled and (self._cooling_items or 'cooling' in self._fresh_results)
                                    else 'disabled')
        self._sync_cooling_surface_export()
        self._cooling_material_editor.configure(state='readonly' if enabled and self._cooling_optic_index() is not None
                                                else 'disabled')
        self._cooling_profile_button.configure(
            state='normal' if enabled and self._cooling_profile_menu.index('end') is not None else 'disabled')
        for editor in (self._cooling_temp_entry,self._cooling_k_entry):
            editor.configure(state='disabled' if fem_running else 'normal')
        self._heat_editors['element'].configure(state='readonly' if self._heat_elements else 'disabled')
        self._heat_editors['quantity'].configure(state='readonly' if self._heat_editors['quantity']['values'] else 'disabled')
        item = self._displayed_heatload_map()
        is_map = bool(item and item.get('watts'))
        has_result = self._heat_result is not None
        for key in ('view','scale','extent','resolution'):
            self._heat_editors[key].configure(state='readonly' if is_map else 'disabled')
        self._heat_notes_button.configure(state='normal' if has_result else 'disabled')
        for button in (self._heat_figure_button,self._heat_csv_button):
            button.configure(state='normal' if is_map else 'disabled')

    def _draw_heatload(self):
        if not hasattr(self,'_heat_table'):
            return
        self.dirty['heatload'] = True
        self._sync_heatload_controls()
        self._render_current()

    def _render_heatload(self):
        self.dirty['heatload'] = False
        panel = self.plot_panels['heatload']
        table = self._heat_table
        table.delete(*table.get_children())
        self._heat_info.set('')
        item = self._displayed_heatload_map()
        if item is None:
            if panel.figure is not None:
                def empty(figure,_):
                    figure.clear()
                    figure.set_layout_engine('none')
                    axis = figure.add_subplot()
                    axis.set_axis_off()
                    axis.text(.5,.5,'Calculate absorbed power for this beamline.',
                              ha='center',va='center',transform=axis.transAxes)
                    return figure
                self.dirty['heatload'] = not panel.redraw(empty,None)
            return
        result = self._heat_result
        quantity = self._heat_quantity_by_label.get(self._heat_values['quantity'].get(),'incident')
        resolution = self._heat_values['resolution'].get()
        grid = _heatmap_grid(item,quantity,resolution) if quantity in item.get('watts',{}) else None
        if not self._heat_lock_colour.get():
            self._heat_colour_max = None
        elif self._heat_colour_max is None and grid is not None:
            peak = float(grid.density.max())
            self._heat_colour_max = peak if peak > 0. else None
        view, scale, extent = (self._heat_values[key].get() for key in ('view','scale','extent'))
        equal = self._heat_equal.get()
        if not panel.redraw(lambda figure,_:create_heatload_figure(result,item,quantity,
            colour_max=self._heat_colour_max,scale=scale,view=view,display_grid=grid,
            extent=extent,resolution=resolution,equal_axes=equal,figure=figure),
            (id(item),quantity,view,extent,equal)):
            self.dirty['heatload'] = True
            if not getattr(self,'_plot_retry_job',None):
                self._plot_retry_job=self.root.after(160,self._retry_plot_draw)
            return
        self._heat_caption.set(result['rml_name']+'  ·  '+_heat_caption(result))
        if 'unavailable' in item:
            self._heat_info.set(item['unavailable'])
            return
        b = item['budget']
        source = result['source']
        rows = [('Source power', source['analytic_W']), ('Outside material band', source['outside_band_W']),
                ('Before element',b['available_W']), ('Clipped / missed',b['clipped_W']),
                ('Incident on surface',b['incident_W'])]
        for key,label in (('absorbed','Absorbed'),('diffracted','Diffracted (all orders)'),
                          ('transmitted','Transmitted'),('reflected','Reflected'),('scattered','Scattered (surface RMS)')):
            if key+'_W' in b:
                rows.append((label,b[key+'_W']))
        if 'selected_order_W' in b:
            rows.append((f'Order {b["selected_order"]:+d}', b['selected_order_W']))
        if b.get('unresolved_W'):
            rows.append(('Unresolved power',b['unresolved_W']))
        for label, power in rows:
            table.insert('','end',text=label,values=(f'{power:.5g} W',))
        if grid is not None:
            _, bounds = _heat_axes(item)
            if all(axis is not None for axis in bounds):
                width, height = (axis[1]-axis[0] for axis in bounds)
                label = 'Optic L × W' if item['element']['kind'] in _HEAT_REFLECTORS else 'Surface W × H'
                table.insert('','end',text=label,values=(f'{width:g} × {height:g} mm',))
            stats = item['stats'][quantity]
            smooth = grid.sigma_mm is not None
            table.insert('','end',text='Smoothed peak' if smooth else 'Peak in displayed cells',
                         values=(f'{float(grid.density.max()):.4g} W/mm²',))
            total = stats['total_W']
            error = stats['standard_error_W']
            if total > 0.:
                uncertainty = f'Sampling SE of integrated power: {error/total:.1%}.'
                if stats['effective_packets'] < 160 or error/total > .08:
                    uncertainty += ' Low sampling support; compare with Fine.'
            else:
                uncertainty = 'No power reached this quantity in the sample.'
            note = f'{uncertainty}\nEffective samples: {stats["effective_packets"]:.0f}\n'
            divisions = str(grid.divisions)
            if smooth:
                sx, sy = grid.sigma_mm
                note += f'Smoothing σ (horizontal × vertical): {sx:.3g} × {sy:.3g} mm.'
            else:
                note += f'Raw cell averages · area ≈ {float(np.median(grid.area)):.3g} mm²'
                if _heat_smooth_request(resolution) and total > 0.:
                    note += '\nToo few effective incident samples to estimate a smooth footprint.'
                table.insert('','end',text='Grid divisions per axis',values=(divisions,))
            peak_eff = None if smooth else stats.get('peak_effective_by_grid',{}).get(divisions)
            if peak_eff is not None and total > 0.:
                table.insert('','end',text='Effective rays in peak cell',values=(f'{peak_eff:.1f}',))
                diag=stats.get('grid_diagnostics',{}).get(divisions,{})
                rel=diag.get('peak_relative_se')
                if rel is not None:
                    table.insert('','end',text='Sampling SE at peak cell',values=(f'{rel:.1%}',))
                if (peak_eff<_HEAT_PEAK_SUPPORT or (rel is not None and rel>_HEAT_PEAK_REL_SE)
                        or diag.get('supported_power_fraction',1.)<.90):
                    note+='\nLow local support. Compare with more samples on this fixed grid.'
            if 'rcwa' in b:
                diagnostic = b['rcwa']
                max_error = max(diagnostic["fourier_delta"],diagnostic.get("slicing_delta",0.),
                                diagnostic["interpolation_delta"])
                note += f'\nRCWA spot checks: {max_error:.2%} abs.'
            self._heat_info.set(note)

    def _broadband_saved_options(self, result):
        options = result.get('transport_options')
        if isinstance(options, dict):
            return options.copy()
        if self._heat_result_path:
            cache = Path(self._heat_result_path).parent
            if cache.name == 'heatload_cache':
                # Results saved before the worker embedded its inputs have a
                # sibling run directory with the original request.
                for path in sorted(cache.parent.glob('heatload_*/request.json'),reverse=True):
                    try:
                        request = json.loads(path.read_text(encoding='utf-8'))
                    except (OSError,ValueError):
                        continue
                    if (isinstance(request,dict) and request.get('cache_key') == result['cache_key']
                            and isinstance(request.get('options'),dict)):
                        return request['options']
        return None

    def _heatload_request(self, *, refine=False):
        raw = self._raw_config()
        document = self._heat_document
        path = resolve_rml_path(raw['rml_path'])
        output = Path(raw['output_dir']).expanduser().resolve()
        result = self._heat_result if refine else None
        if refine and (not result or result.get('rml_sha256') != document['rml_sha256']
                       or not (target := _broadband_refinement_level(result))):
            raise ValueError('Refine requires a complete Broadband result with a higher sampling level available.')
        options = self._broadband_saved_options(result) if refine else None
        if options is None:
            options = {key:self._heat_values[key].get().strip() for key in (
                       'energy_eV','c_factor','current_mA','sampling','source_setting','k','harmonic',
                       'front_width_mm','front_height_mm')}
            options['crystal_retune'] = self._heat_retune.get()
            if options['source_setting']==_HEAT_TUNE_ENERGY:
                options['k'] = ''
            for key in ('grating_line_density_l_mm','exit_slit_height_mm','exit_slit_element','undulator_sync',
                        'undulator_offset_ev','output_dir'):
                options[key] = raw.get(key)
        if refine:
            options['sampling'] = result['sampling']
            previous = _heat_configuration(document,options)
            if _heat_cache_key(document,previous) != result['cache_key']:
                raise ValueError('Restore the original transport inputs or calculate a new Broadband result before refining.')
            options.pop('point_samples',None)
            options['sampling'] = target
        config = _heat_configuration(document,options)
        stamp = _heat_cache_key(document,config)
        return dict(rml_path=str(path),rml_sha256=document['rml_sha256'],options=options), output, stamp

    def _start_heatload(self, *, refine=False, for_cooling=False):
        if self.busy or self.closing or getattr(self,'_cooling_running',False) or not self._heat_document:
            return
        label = 'Broadband' if self.right_tabs.select() == str(self.tabs['broadband']) else 'Heatload'
        try:
            # A user can adjust a jaw in RAY and save under the same path.
            # Refresh at Run, even when the Files entry has not emitted an edit.
            path = resolve_rml_path(self._raw_config()['rml_path'])
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != self._heat_document['rml_sha256']:
                if refine:
                    raise ValueError('The RML has changed. Calculate Broadband with the edited RML before refining.')
                self._load_rml(show_error=False)
                if not self._heat_document:
                    raise ValueError('The edited input RML could not be loaded. Check Settings → Files.')
            request, output, stamp = self._heatload_request(refine=refine)
            fresh = for_cooling or 'power' in self._fresh_results
            cached = self._heat_result
            if (not fresh and not refine and cached and not cached.get('partial')
                    and cached.get('cache_key') == stamp
                    and cached.get('rml_sha256') == self._heat_document['rml_sha256']):
                self._heatload_element_changed()
                self._broadband_changed()
                self._heat_status.set('Reused matching power and spectra in memory.')
                self.status.set(f'{label} ready')
                self.activity.set(f'{label} ready')
                return
            directory = output/('heatload_'+_gui_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            directory.mkdir(parents=True,exist_ok=False)
            result_path = (directory if fresh else output/'heatload_cache')/f'heatload_{stamp}.npz'
            cancel_path = directory/'cancel.requested'
            request_path = directory/'request.json'
            request.update(cancel_file=str(cancel_path),reuse_cache=not fresh,cache_key=stamp,fresh_calculation=fresh,
                           rcwa_cache=str(output/'heatload_cache'/'rcwa'))
            _atomic_json(request_path,request)
            env = worker_environment(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            kwargs = dict(stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',
                          errors='replace',bufsize=1,env=env)
            if os.name=='nt':
                kwargs['creationflags'] = getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
            else:
                kwargs['start_new_session'] = True
            process = subprocess.Popen(workbench_command(WORKBENCH_ENTRY,
                '--heatload',str(request_path),str(result_path)),**kwargs)
            self.process = process
            self._worker_kind = 'heatload'
            self._heat_run_label = label
            self._cooling_after_heatload = for_cooling
            self.busy = True
            self._fresh_run_started('power')
            if for_cooling:
                self._fresh_run_started('cooling')
            self.cancel_requested = False
            self._cancel_at = None
            self.cancel_file = cancel_path
            self._heat_pending_path = result_path
            self._heat_refining = refine
            self._heat_error = None
            self._execution_snapshot = None
            self.started = self._stage_started = self._last_activity = time.monotonic()
            self._stage_name = label
            self._reset_stage_eta()
            self.progress['value'] = 0
            self.remaining.set('Remaining  —')
            self._monitor.set_worker_pid(process.pid)
            if refine:
                level = request['options']['sampling']
                self._heat_status.set(f'Refining broadband · {level} · {_HEAT_COUNTS[level]:,} start rays…')
                self.status.set(f'Broadband refinement running · {level}')
            else:
                self._heat_status.set(f'Calculating {label.lower()}…')
                self.status.set(f'{label} running')
            self._sync_activity()

            def read_worker():
                try:
                    for line in process.stdout:
                        if self.EVENT_PREFIX in line:
                            try:
                                self.queue.put(('heatload_event',json.loads(line.split(self.EVENT_PREFIX,1)[1])))
                            except json.JSONDecodeError:
                                self.queue.put(('log',line.rstrip()))
                        else:
                            self.queue.put(('log',line.rstrip()))
                finally:
                    process.stdout.close()
                    self.queue.put(('heatload_exit',process.wait()))
            threading.Thread(target=read_worker,name='heatload-output',daemon=True).start()
        except (OSError,ValueError,KeyError,TypeError) as error:
            self._heat_status.set(str(error))
            self.status.set(f'{label} failed')
            self._event_log(f'{label} · {error}')

    def _handle_heatload_event(self,event):
        self._last_activity = time.monotonic()
        label = self._heat_run_label
        message = event.get('message')
        stage = str(event.get('stage') or 'Heatload')
        if stage == 'Heatload':
            stage = label
            event = dict(event,stage=stage)
        if stage!=getattr(self,'_stage_name',''):
            self._stage_name=stage
            self._stage_started=self._last_activity
            self.progress['value']=0
        if event.get('type')=='error':
            self._heat_error = message
        if event.get('percent') is not None:
            self.progress['value'] = float(event['percent'])
        self._update_stage_remaining(event,self._last_activity)
        if message:
            self._heat_status.set(message)
            self._event_log(f'{label} · {message}')
        if event.get('traceback'):
            self._append_log(event['traceback'])

    def _finish_heatload(self, exit_code):
        label = self._heat_run_label
        cool_after = getattr(self, '_cooling_after_heatload', False)
        self._cooling_after_heatload = False
        if not self.cancel_requested and exit_code==0:
            try:
                result = load_heatload_result(self._heat_pending_path, self._heat_document)
                if result['rml_sha256'] != self._heat_document['rml_sha256']:
                    raise ValueError(f'{label} result belongs to a different input RML.')
                if self._heat_refining and result.get('partial'):
                    raise ValueError('Refinement produced a partial result. The previous result is still displayed.')
                self._heat_result = result
                self._heat_result_path = self._heat_pending_path
                if self._heat_refining:
                    self._heat_sampling.set(result['sampling'])
                self._refresh_cooling_maps()
                self._heat_caption.set(result['rml_name']+'  ·  '+_heat_caption(result))
                self.root.after_idle(self._heatload_element_changed)
                self._broadband_changed()
                self.progress['value'] = 100
            except (OSError,ValueError,KeyError) as error:
                self._heat_error = str(error)
        self.busy = False
        self._heat_pending_path = None
        self.process = None
        self._worker_kind = 'scan'
        self._monitor.set_worker_pid(None)
        self.remaining.set('Remaining  —')
        if self.cancel_requested:
            title, detail = f'{label} cancelled','Previous completed result is still displayed.'
        elif exit_code != 0 or self._heat_error:
            title, detail = f'{label} failed',self._heat_error or f'Worker exit {exit_code}. See Run log.'
        elif self._heat_result.get('partial'):
            title, detail = f'Partial {label} result','Some optical models are missing. See Model / balance.'
        else:
            title, detail = f'{label} ready','Footprints and spectra for each element are ready. Changing the view reuses this calculation.'
        self._heat_status.set(detail)
        self.status.set(title)
        self.activity.set(title)
        self._sync_activity()
        if cool_after:
            if not self.cancel_requested and exit_code == 0 and not self._heat_error and not self._heat_result.get('partial'):
                self.root.after_idle(self._start_cooling_calculation)
            else:
                self._cooling_status.set(f'{title}. {detail}')

    def _show_heatload_notes(self):
        if self._heat_result is None:
            return
        notes = list(self._heat_result['notes'])
        source = self._heat_result['source']
        notes.append(f'Source estimate {source["integrated_W"]:.6g} W; independent total {source["analytic_W"]:.6g} W; '
                     f'{source["sample_count"]:,} quasi-random samples.')
        if source['resonance_ev'] is not None:
            notes.append(f'On-axis resonance H{source["harmonic"]}: {source["resonance_ev"]:.6g} eV.')
        notes.append('Power by element (incident W / absorbed W / continued W):')
        for row in self._heat_result['budgets']:
            if row.get('unavailable'):
                notes.append(f'{row["name"]}: unavailable')
            else:
                values = [row.get(key) for key in ('incident_W','absorbed_W','continued_W')]
                notes.append(row['name']+'   '+' / '.join('—' if v is None else f'{v:.5g}' for v in values))
        popup = tk.Toplevel(self.root)
        popup.title('Heatload · model and power balance')
        popup.transient(self.root)
        _size_reading_window(popup, self.root, 720, 580)
        popup.bind('<Escape>', lambda _:popup.destroy())
        popup.focus_set()
        ttk.Button(popup,text='Close',command=popup.destroy).pack(side='bottom', anchor='e', padx=10, pady=(0,8))
        box = ttk.Frame(popup,padding=10)
        box.pack(fill='both',expand=True)
        view = tk.Text(box,wrap='word',padx=8,pady=8)
        scroll = ttk.Scrollbar(box,command=view.yview)
        view.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        view.pack(side='left',fill='both',expand=True)
        view.insert('1.0','\n\n'.join(notes))
        view.configure(state='disabled')

    def _export_heatload_figure(self):
        panel = self.plot_panels['heatload']
        if not self._displayed_heatload_map() or panel.figure is None:
            return
        path = ask_save_file(parent=self.root,title='Export Heatload figure',
            defaultextension='.png',initialfile='heatload.png',filetypes=[('PNG','*.png'),('PDF','*.pdf'),('SVG','*.svg')])
        if path:
            try:
                panel.figure.savefig(path,dpi=180,bbox_inches='tight')
            except (OSError,ValueError) as error:
                messagebox.showerror('Export Heatload figure',str(error),parent=self.root)

    def _export_heatload_map(self):
        item = self._displayed_heatload_map()
        quantity = self._heat_quantity_by_label.get(self._heat_values['quantity'].get())
        if item is None or quantity not in item.get('watts',{}):
            return
        filename = re.sub(r'[^a-zA-Z0-9_-]+','_',item['element']['name'])
        path,profile = self._ask_ascii_export('Export Heatload map',f'heatload_{filename}_{quantity}.txt')
        if path:
            try:
                export_heatload_csv(self._heat_result,item,quantity,self._heat_values['resolution'].get(),path,
                                    profile=profile)
                self.status.set('Heatload map exported: '+Path(path).name)
            except (OSError,ValueError) as error:
                messagebox.showerror('Export Heatload map',str(error),parent=self.root)


    def _parameter_panel(self, parent, title, icon, *, summary=None, scroll=False):
        """Keep the live editors in one persistent dialog, including all their bindings."""
        if not hasattr(self, '_parameter_panels'):
            self._parameter_panels = []
        popup = tk.Toplevel(self.root)
        popup.withdraw()
        popup.title(title)
        popup.transient(self.root)
        host = ttk.Frame(parent, style='Card.TFrame')
        host.pack(fill='x', pady=(4, 2))
        button = ttk.Button(host, text=title+'…', style='Action.TButton')
        button.pack(fill='x')
        _parameter_icon(button, icon)
        if summary:
            variables, describe = summary
            detail = ttk.Label(host, style='Muted.TLabel', width=1, wraplength=225, justify='left')
            detail.pack(fill='x', pady=(2,0))
            detail.bind('<Configure>', lambda event: detail.configure(wraplength=max(100,event.width-5)))
            def refresh(*_):
                detail.configure(text=describe(*(v.get().strip() for v in variables)))
            button.summary = detail
            for variable in variables:
                variable.trace_add('write', refresh)
            refresh()

        def close(event=None):
            if popup.grab_current() == popup:
                popup.grab_release()
            popup.withdraw()
            popup.anchor.focus_set()

        def show(anchor=button):
            popup.anchor = anchor
            _show_workbench_anchored_dialog(popup, anchor)
            popup.lift()
            popup.focus_set()

        button.show_panel = show
        button.configure(command=show)
        popup.protocol('WM_DELETE_WINDOW', close)
        popup.bind('<Escape>', close)
        frame = ttk.Frame(popup, style='Card.TFrame', padding=14)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text=title, style='Section.TLabel').pack(anchor='w', pady=(0,8))
        footer = ttk.Frame(frame, style='Card.TFrame')
        footer.pack(side='bottom', fill='x', pady=(12,0))
        ttk.Label(footer, text='Changes apply immediately.', style='Muted.TLabel').pack(side='left')
        ttk.Button(footer, text='Done', command=close, style='Action.TButton').pack(side='right', padx=(18,0))
        if scroll:
            form = _WorkbenchScrollForm(frame)
            popup.scroll_form = form
            form.frame.pack(fill='both', expand=True)
            body = form.body
        else:
            body = ttk.Frame(frame, style='Card.TFrame')
            body.pack(fill='both', expand=True)
        self._parameter_panels.append((button, popup, body))
        return body

    def _open_setup(self,group='Files'):
        self.right_tabs.select(self.tabs['setup'])
        self.setup_notebook.select(self.forms[group].frame)

    def _scan_shortcut(self,event=None):
        if self.right_tabs.select()==str(self.tabs['energy']) and not self.busy and not self.root.grab_current():
            if self._footprint_active():
                self.start_calculation(point_action='point')
            else:
                self.start_calculation()
            return 'break'

    def _footprint_active(self):
        return self._energy_result_view.get() == '2d' and self.scan_views['2d'].get() == _FOOTPRINT_VIEW

    def _dcm_scan(self):
        controls = self._pgm_controls
        return bool(controls.get('dcm_available') and not controls.get('grating_name'))

    def _energy_only_scan(self):
        return self._dcm_scan() or bool(self._scan_rml_document() and
            not self._pgm_controls.get('pgm_available') and not _heat_ml_pair(self._scan_rml_document()))

    def _fixed_c_curve(self):
        return self._energy_result_view.get() == '2d' and not self._energy_only_scan()

    def _default_bragg_curve(self):
        document = self._scan_rml_document()
        return bool(self._fixed_c_curve() and not self._footprint_active()
                    and self.scan_engine.get() == _SCAN_INTERNAL
                    and document and _heat_ml_pair(document))

    def _sync_dcm_sampling(self):
        # Scope the adaptive preset to the DCM. Keep manual edits during a scan.
        keys = ('rays_per_point', 'adaptive_min_rays', 'adaptive_max_rays', 'adaptive_rays')
        saved = getattr(self, '_pre_dcm_sampling', None)
        if self._dcm_scan() == (saved is not None):
            return
        if saved is None:
            saved = {k:self.variables[k].get() for k in keys}
            def count(key):
                try:
                    return int(saved[key])
                except ValueError:
                    return DEFAULT_CONFIG[key]
            floor = max(262144, count('adaptive_min_rays'))
            pilot = max(floor, count('rays_per_point'))
            maximum = count('adaptive_max_rays')
            if maximum <= pilot:
                maximum = max(DEFAULT_CONFIG['adaptive_max_rays'], 2*pilot)
            values = dict(zip(keys, (pilot, floor, maximum, True)))
            self._pre_dcm_sampling = saved
            self._pre_dcm_heat_sampling = self._heat_sampling.get()
            if _HEAT_COUNTS[self._pre_dcm_heat_sampling] < _HEAT_COUNTS['Fine ×4']:
                self._heat_sampling.set('Fine ×4')
        else:
            values = saved
            self._pre_dcm_sampling = None
            self._heat_sampling.set(self._pre_dcm_heat_sampling)
        previous = self._suspend
        self._suspend = True
        try:
            for key, value in values.items():
                self.variables[key].set(value)
        finally:
            self._suspend = previous

    def _curve_scan_settings(self, settings):
        value = self.point_c.get().strip().replace(',', '.')
        if not value:
            value = inspect_grating(resolve_rml_path(settings['rml_path'])).reference_cff
        return dict(settings, c_values=[_energy_input_number(value, 'point_c', 'a curve c value', above=1.)],
                    mode='PRECISION')

    def _checked_scan_grid(self, settings):
        labels = {'energy_min_ev': 'a start energy in eV', 'energy_max_ev': 'a stop energy in eV',
                  'energy_step_ev': 'an energy step in eV'}
        values = {key: _energy_input_number(settings[key], key, label) for key, label in labels.items()}
        if values['energy_max_ev'] < values['energy_min_ev']:
            raise _EnergyInputError('energy_max_ev', 'Energy stop must be at least Energy start.')
        return dict(settings, **values)

    def _clear_scan_input_error(self, *_):
        if self._scan_invalid_editor is not None:
            self._scan_invalid_editor.state(('!invalid',))
            self._scan_invalid_editor = None
        self._scan_input_error.pack_forget()
        self._scan_error_message.set('')

    def _show_scan_input_error(self, error):
        self._clear_scan_input_error()
        self._set_scan_inputs_visible(True)
        self._scan_error_message.set(str(error))
        run = self.scan_buttons[0][0]
        self._scan_input_error.pack(fill='x', pady=(2,3), **({'before':run} if run.winfo_manager() else {}))
        editor = self._scan_input_fields.get(error.field)
        if editor is not None:
            self._scan_invalid_editor = editor
            editor.state(('invalid',))
            self._scan_form.reveal(editor)
            editor.focus_set()

    def _show_mirror_response(self, element):
        from .mirror_response import draw_response, mirror_response
        try:
            energy = source_radiation_parameters(self._scan_rml_document())['reference_energy_ev']
            response = mirror_response(element, energy)
        except (ValueError, KeyError, TypeError) as error:
            messagebox.showerror('ML mirror', str(error), parent=self.root)
            return
        popup = tk.Toplevel(self.root)
        popup.title('ML mirror · RML reference')
        popup.geometry('980x520')
        popup.transient(self.root)
        panel = _WorkbenchPlotPanel(popup)
        popup.update_idletasks()
        panel.redraw(lambda fig, _: draw_response(fig, element['name'], response), element['name'])
        popup.bind('<Escape>', lambda _:popup.destroy())

    def _sync_energy_scan_inputs(self):
        fixed_c = self._fixed_c_curve()
        bragg = self._default_bragg_curve()
        footprint = self._footprint_active()
        show_grid = self._energy_result_view.get() == 'map' and not self._energy_only_scan()
        if hasattr(self, '_scan_more'):
            from .mirror_response import repeated_mirrors
            document = self._scan_rml_document()
            revision = (document or {}).get('rml_sha256')
            if revision != getattr(self, '_mirror_menu_revision', None):
                menu = self._scan_more
                while menu.index('end') is not None and menu.index('end') > self._fixed_menu_end:
                    menu.delete('end')
                for mirror in repeated_mirrors(document):
                    menu.add_command(label=f"ML mirror response · {mirror['name']}…",
                                     command=lambda m=mirror:self._show_mirror_response(m))
                self._mirror_menu_revision = revision
        if hasattr(self, '_scan_first_step'):
            if self._scan_rml_document() is None:
                hint = 'Open a beamline RML to set up a scan.'
            elif footprint:
                hint = 'Trace point (F5) records all elements with Internal. Select Element and Stage above the plot.'
            elif show_grid:
                hint = 'Set the energy and c ranges. Preview workload shows how many points will be traced.'
            elif bragg:
                hint = 'On Bragg finds c at each energy. Use Fixed c for a constant setting.'
            elif fixed_c:
                hint = 'Set the scan range or trace one point for footprints.'
            else:
                hint = 'Set the energy range. Energy only · no c scan. Fixed optics follow the RML geometry.'
            if self.scan_engine.get() == _SCAN_RAY and self.variables['undulator_sync'].get() in (BLUE_50, CUSTOM):
                hint = 'Choose Internal (spectral) for the selected Gap detuning.'
            if self.variables['undulator_sync'].get() != ON_AXIS and getattr(self, '_transport_source', None) and self._transport_source['kind']=='undulator':
                hint += ' Compare tracers requires Gap → On-axis resonance.'
            self._scan_first_step.set(hint)
            for run, _, _, _ in self.scan_buttons:
                run.configure(text='Trace On Bragg' if bragg else 'Run energy scan' if self._energy_only_scan() else
                                   'Run energy map' if show_grid else 'Run energy curve')
        if footprint:
            self._scan_range_row.pack_forget()
            self._scan_plan_button.pack_forget()
            self.scan_buttons[0][0].pack_forget()
        elif not self._scan_range_row.winfo_manager():
            self._scan_range_row.pack(fill='x',before=self._scan_aperture_button.master)
            self._scan_plan_button.pack(fill='x',pady=(3,0))
            self.scan_buttons[0][0].pack(fill='x',pady=(3,0))
        if self._energy_result_view.get() == '2d' and not footprint:
            self._edge_controls.pack(fill='x')
        else:
            self._edge_controls.pack_forget()
        self._sync_edge_refinement()
        if self._energy_result_view.get() == '2d' and not footprint and self.bragg_curve_button.winfo_manager():
            self._curve_scan_actions.pack(fill='x',pady=(2,0),before=self.scan_buttons[0][0])
        else:
            self._curve_scan_actions.pack_forget()
        self._scan_point_label.configure(text='Curve c / single-point trace' if fixed_c and not footprint else 'Single-point trace')
        if fixed_c:
            self._scan_method_row.pack_forget()
        elif not self._scan_method_row.winfo_manager():
            self._scan_method_row.pack(fill='x',pady=(1,3),before=self._scan_optics_row)
        for row, point_row in self.c_range_rows:
            if not show_grid:
                row.pack_forget()
            elif not row.winfo_manager():
                row.pack(fill='x',before=point_row)
        for group, entry in self.trace_budgets:
            if show_grid and self.variables['mode'].get() == 'SURVEY':
                if not group.winfo_manager():
                    group.pack(fill='x')
                entry.configure(state='disabled' if self.busy else 'normal')
            else:
                group.pack_forget()

    def _build_scan_actions(self, parent, result_parent, split):
        specs={spec['key']:spec for spec in PARAMETER_SCHEMA}
        row=ttk.Frame(parent,style='Card.TFrame',padding=(12,5,12,4))
        row.pack(side='bottom', fill='x')
        form = self._scan_form = _WorkbenchScrollForm(parent)
        form.frame.pack(fill='both', expand=True)
        inputs = form.body
        inputs.configure(padding=(4,9,4,4))
        ttk.Label(inputs, text='Scan setup', font=(self.font,12,'bold'),
                  style='Card.TLabel', padding=(12,0,0,6)).pack(anchor='w')
        self._scan_input_fields = {}
        self._scan_invalid_editor = None
        self._scan_error_message = tk.StringVar()
        self._scan_input_error = ttk.Label(row, textvariable=self._scan_error_message,
                                          style='InputError.TLabel', justify='left')
        self._scan_first_step = tk.StringVar()
        guide = ttk.Label(inputs, textvariable=self._scan_first_step, style='Muted.TLabel',
                          padding=(12,0,9,3), justify='left')
        guide.pack(fill='x')
        guide.bind('<Configure>', lambda event: guide.configure(wraplength=max(100,event.width-24)), add='+')
        row.bind('<Configure>', lambda event: self._scan_input_error.configure(wraplength=max(100,event.width-36)), add='+')
        settings_row = self._parameter_panel(inputs, 'Tracer and sampling', 'rays',
            summary=((self.scan_engine, self.variables['optics_mode'], self.scan_sampling),
                     lambda tracer, optics, sampling: f'{tracer} · {optics} · {sampling}'))
        self._scan_range_row=energy_row=ttk.Frame(inputs,style='Card.TFrame',padding=(12,3,12,2))
        energy_row.pack(fill='x')
        aperture_row = self._parameter_panel(inputs, 'Entrance aperture', 'aperture',
            summary=((self.variables['front_width_mm'], self.variables['front_height_mm']),
                     lambda w, h: f"{w or 'RML'} × {h or 'RML'} mm"))
        self._scan_aperture_button = self._parameter_panels[-1][0]
        self._source_aperture_button.configure(command=lambda: self._scan_aperture_button.show_panel(self._source_aperture_button))
        c_row=ttk.Frame(inputs,style='Card.TFrame',padding=(12,3,12,2))
        c_row.pack(fill='x')
        self._build_c_range(c_row)
        preset = ttk.Frame(c_row, style='Card.TFrame')
        preset.pack(fill='x', pady=(3,1))
        grid_label = ttk.Label(preset,text='Grid detail',style='Card.TLabel')
        grid_label.pack(side='left')
        self.scan_grid_selector = ttk.Combobox(preset,textvariable=self.scan_grid_detail,
            values=(*_SCAN_GRID_PRESETS,'Custom'),width=9,state='disabled')
        self.scan_grid_selector.pack(side='right',fill='x',expand=True,padx=(8,0))
        self.scan_grid_selector.bind('<<ComboboxSelected>>',self._apply_scan_grid_detail)
        form.bind_combobox(self.scan_grid_selector)
        _parameter_help(self.scan_grid_selector,
            'Base steps (energy, c): Quick 50 eV / 0.40, Standard 25 eV / 0.25, Fine 10 eV / 0.20. '
            'Internal ML-PGM also targets local c spacing of 0.10, 0.05 or 0.01 around the Bragg band. '
            'With Custom, edit Energy step and c step directly and, where available, the local Bragg controls below.',grid_label)
        self._ml_guide_button = ttk.Checkbutton(c_row,text='Use MonoDesign guide',
            variable=self.variables['ml_survey_use_monodesign'])
        _parameter_help(self._ml_guide_button,specs['ml_survey_use_monodesign']['help'])
        self._custom_bragg_row = ttk.Frame(inputs,style='Card.TFrame',padding=(12,3,12,2))
        for key,title in (('ml_bragg_wing_step_c','Bragg c step'),('ml_bragg_wing_span_c','Bragg range ±c')):
            field = ttk.Frame(self._custom_bragg_row,style='Card.TFrame')
            field.pack(fill='x',pady=(1,3))
            label = ttk.Label(field,text=title,style='Card.TLabel')
            label.pack(side='left')
            entry = ttk.Entry(field,textvariable=self.variables[key],width=8)
            entry.pack(side='right',fill='x',expand=True,padx=(8,0))
            self.energy_grid_entries.append(entry)
            _parameter_help(entry,specs[key]['help'],label)
        point_row=ttk.Frame(inputs,style='Card.TFrame',padding=(12,3,12,5))
        point_row.pack(fill='x')
        self._grid_point_row = point_row
        self.c_range_rows.append((c_row,point_row))
        result_bar=ttk.Frame(result_parent,style='Card.TFrame',padding=(12,8,12,4))
        result_bar.pack(fill='x')
        result_bar, result_actions = self._toolbar_groups(result_bar)
        navigation=ttk.Frame(row,style='Card.TFrame')
        navigation.pack(fill='x')

        self._scan_inputs_toggle, self._set_scan_inputs_visible = self._build_input_toggle(
            split, parent, result_actions)
        sampling_help=(f"Standard starts with {_SCAN_SAMPLING_PRESETS['Standard']:,} source rays or samples per point. "
                       f"Fine starts with {_SCAN_SAMPLING_PRESETS['Fine']:,} for better sampling statistics. "
                       "With Adaptive enabled, the limits expand if needed to include this starting count. "
                       "Set an exact count in Advanced → Scan and optics.")
        for title,variable,choices,width,hint in (
            ('Scan tracer',self.scan_engine,(_SCAN_INTERNAL,_SCAN_RAY),19,_SCAN_ENGINE_HELP),
            ('Method',self.variables['mode'],specs['mode']['choices'],11,specs['mode']['help']),
            ('Optics',self.variables['optics_mode'],specs['optics_mode']['choices'],9,specs['optics_mode']['help']),
            ('Sampling',self.scan_sampling,tuple(_SCAN_SAMPLING_PRESETS),10,sampling_help),
        ):
            group=ttk.Frame(settings_row,style='Card.TFrame')
            group.pack(fill='x',pady=(1,3))
            if variable is self.variables['mode']:
                self._scan_method_row = group
            elif variable is self.variables['optics_mode']:
                self._scan_optics_row = group
            label=ttk.Label(group,text=title,style='Card.TLabel')
            label.pack(side='left')
            selector=ttk.Combobox(group,textvariable=variable,values=choices,state='readonly',width=width)
            selector.pack(side='right',fill='x',expand=True,padx=(8,0))
            form.bind_combobox(selector)
            _parameter_help(selector,hint,label)
            self.scan_selectors.append(selector)
            if variable is self.scan_sampling:
                selector.bind('<<ComboboxSelected>>',self._apply_scan_sampling)
        budget_group=ttk.Frame(settings_row,style='Card.TFrame')
        budget_label=ttk.Label(budget_group,text='Trace budget',style='Card.TLabel')
        budget_label.pack(side='left')
        budget=ttk.Entry(budget_group,textvariable=self.variables['survey_max_ray_points'],width=7)
        budget.pack(side='left',padx=(4,0))
        _parameter_help(budget,specs['survey_max_ray_points']['help'],budget_label)
        self.trace_budgets.append((budget_group,budget))
        for field,title,hint in (
            ('energy_min_ev','Energy start [eV]','First energy in the scan range. The scan begins at this value.'),
            ('energy_max_ev','Energy stop [eV]','Upper energy boundary. The last point is the last complete increment that does not exceed this value.'),
            ('energy_step_ev','Energy step [eV]','Spacing of the base energy grid. Curves can add exact points near absorption edges. Survey maps can trace intermediate energies to support interpolation.'),
        ):
            group=ttk.Frame(energy_row,style='Card.TFrame');group.pack(fill='x',pady=(1,3))
            label=ttk.Label(group,text=title,style='Card.TLabel');label.pack(side='left')
            entry=ttk.Entry(group,textvariable=self.variables[field],width=10)
            self._scan_input_fields[field] = entry
            entry.pack(side='right',fill='x',expand=True,padx=(8,0))
            _parameter_help(entry,hint,label)
            self.energy_grid_entries.append(entry)
        ttk.Label(aperture_row, text='Full opening shared with Source, Heatload and Broadband.',
                  style='Muted.TLabel',wraplength=310).pack(anchor='w',pady=(3,8))
        self._scan_aperture_editors = []
        for key, title in (('front_width_mm','Width [mm]'),('front_height_mm','Height [mm]')):
            field = ttk.Frame(aperture_row,style='Card.TFrame')
            field.pack(fill='x',pady=(1,3))
            label = ttk.Label(field,text=title,style='Card.TLabel')
            label.pack(side='left')
            editor = ttk.Entry(field,textvariable=self.variables[key],width=8,state='disabled')
            editor.pack(side='right',fill='x',expand=True,padx=(8,0))
            _parameter_help(editor,specs[key]['help']+
                            ' Available when the loaded RML has an adjustable entrance aperture.',label)
            self._scan_aperture_editors.append(editor)
            self.variables[key].trace_add('write', self._source_aperture_changed)
        self._scan_point_label=ttk.Label(point_row,text='Single-point trace',style='Section.TLabel')
        self._scan_point_label.pack(anchor='w',pady=(3,1))
        point_fields=ttk.Frame(point_row,style='Card.TFrame')
        point_fields.pack(fill='x')
        point_label=ttk.Label(point_fields,text='E [eV]',style='Card.TLabel')
        point_label.pack(side='left')
        ebox=ttk.Entry(point_fields,textvariable=self.point_energy,width=8)
        ebox.pack(side='left',padx=(4,8))
        _parameter_help(ebox,
            'Photon energy for Trace point and Compare tracers. Blank uses the RML reference.',
            point_label)
        c_label=ttk.Label(point_fields,text='c',style='Card.TLabel')
        c_label.pack(side='left')
        cbox=ttk.Combobox(point_fields,textvariable=self.point_c,width=7)
        form.bind_combobox(cbox)
        cbox.pack(side='left',padx=(3,8))
        self._scan_input_fields.update(point_energy=ebox, point_c=cbox)
        _parameter_help(cbox,
            'PGM c = cos β / cos α for Energy curves and single-point calculations. Choose or type a value. Blank uses the RML reference.',
            c_label)
        buttons=[]
        for label,action in [('Trace point','point'),('Compare tracers','compare')]:
            button=ttk.Button(point_row,text=label,style='Run.TButton' if action=='point' else 'Action.TButton',
                              command=lambda a=action:self.start_calculation(point_action=a))
            button.pack(fill='x',pady=(3,0))
            buttons.append(button)
        _WorkbenchTooltip(buttons[0],'Trace one operating point. The Internal tracer records footprints at all elements. Blank E and c use RML reference values.')
        _parameter_icon(buttons[1], 'rays')
        _WorkbenchTooltip(buttons[1],'Use On-axis resonance for both tracers with equal fixed sample counts. Compare photon-weighted widths and absolute flux densities on common axes.')
        self._edge_controls = ttk.Frame(point_row, style='Card.TFrame')
        ttk.Label(self._edge_controls,text='Edge material',style='Section.TLabel').pack(anchor='w',pady=(9,2))
        self._edge_refine_material = ttk.Combobox(self._edge_controls,width=16,state='disabled')
        self._edge_refine_material.pack(fill='x',pady=(0,3))
        form.bind_combobox(self._edge_refine_material)
        self._edge_refine_material.bind('<<ComboboxSelected>>',self._sync_edge_refinement)
        _WorkbenchTooltip(self._edge_refine_material,'Select a material to refine all of its absorption edges in the displayed curve.')
        self._edge_refine_hint = tk.StringVar()
        hint = ttk.Label(self._edge_controls,textvariable=self._edge_refine_hint,style='Muted.TLabel',width=1,
                         wraplength=230,justify='left')
        hint.pack(fill='x')
        hint.bind('<Configure>',lambda event:hint.configure(wraplength=max(100,event.width-4)))
        self._edge_refine_bundle = None
        self._edge_refine_curve = ttk.Button(self._edge_controls,text='Refine absorption edges',
            style='Action.TButton',command=self._start_edge_refinement,state='disabled')
        _parameter_icon(self._edge_refine_curve, 'grid')
        self._edge_refine_curve.pack(fill='x',pady=(3,0))
        _WorkbenchTooltip(self._edge_refine_curve,
            'Run or open an Internal energy curve and choose a material. Add traces at steps down to 0.1 eV. '
            'Uses the curve’s saved settings and accurate optics. Compatible trace points are reused.')
        self.point_controls.append((ebox,cbox,buttons))
        for field in ('energy_min_ev', 'energy_max_ev', 'energy_step_ev'):
            self.variables[field].trace_add('write', self._clear_scan_input_error)
        for variable in (self.point_energy, self.point_c, *self._c_range_inputs):
            variable.trace_add('write', self._clear_scan_input_error)
        self._curve_scan_actions=ttk.Frame(row,style='Card.TFrame')
        self.bragg_curve_button=ttk.Button(self._curve_scan_actions,text='Run curve · Fixed c',style='Action.TButton',
            command=lambda:self.start_calculation(single=True))
        _WorkbenchTooltip(self.bragg_curve_button,
            'Use the same Curve c value at every energy instead of following the Bragg setting.')
        run=ttk.Button(row,text='Run scan',style='Run.TButton',command=self.start_calculation)
        stop=ttk.Button(row,text='Stop scan',style='Stop.TButton',command=self.cancel_calculation,state='disabled')
        setup=ttk.Button(navigation,text='Advanced…',style='Compact.TButton',command=lambda:self._open_setup('Advanced'))
        _parameter_icon(setup, 'settings')
        self._scan_plan_button=plan=ttk.Button(row,text='Preview workload…',style='Compact.TButton',command=self._show_scan_plan)
        opened=ttk.Button(result_bar,text='Open scan result…',style='Compact.TButton',command=self.open_result)
        export=ttk.Button(result_bar,text='Export exact ASCII…',style='Compact.TButton',command=self.export_exact_data,state='disabled')
        for button in (opened,export):
            button.pack(side='left',padx=(0,5))
        self._result_cache_button(result_bar, 'energy').pack(side='left', padx=(0,5))
        setup.pack(side='left')
        plan.pack(fill='x',pady=(3,0))
        run.pack(fill='x',pady=(3,0))
        tools=ttk.Menubutton(result_bar,text='More',style='Compact.TMenubutton',direction='below')
        actions=tk.Menu(tools,tearoff=False)
        self._scan_more = actions
        actions.add_command(label='Export plot data (may be interpolated)…', command=lambda:self.export_data(plot=True))
        actions.add_command(label='Diode calculator…',command=lambda:self.scan_context.diode_dialog())
        actions.add_separator()
        actions.add_command(label='Delete stored trace cache…',command=self._empty_scan_cache)
        self._fixed_menu_end = actions.index('end')
        tools.configure(menu=actions)
        tools.pack(side='left',padx=(0,5))
        self._refine_button = ttk.Menubutton(result_actions,text='Refine map…',style='Compact.TMenubutton',state='disabled')
        levels = tk.Menu(self._refine_button,tearoff=False)
        for level,budget in REFINEMENT_LEVELS.items():
            levels.add_command(label=f'{level} · up to {budget} traces',
                               command=lambda mode=level:self._start_map_refinement(mode))
        self._refine_button.configure(menu=levels)
        _WorkbenchTooltip(self._refine_button,'Subdivide energy and c intervals of the selected Internal map and trace additional points near steep gradients or sparse support. The previous scan is available in History.')
        self.scan_buttons.append((run,stop,opened,export))
        self.scan_cache_buttons.append(tools)
        compact = tk.StringVar()
        def sync_summary(*_):
            full = self.result_caption.get()
            header = full.split('\n')[0]
            if ' · ' in header:
                header = header.replace('Internal (spectral)', 'Internal').replace('PRECISION / ', '')
                header = header.replace(' · 0.1% source band', '').replace('Gap On-axis resonance', 'On-axis')
            compact.set(header)
        self.result_caption.trace_add('write', sync_summary)
        sync_summary()
        caption=ttk.Label(result_bar,textvariable=compact,style='Muted.TLabel',justify='left',width=16,
                          padding=(7,0,0,0))
        self._energy_result_caption = caption
        _WorkbenchTooltip(caption, 'Open Details for the complete tracer, sampling and cache information.')
        caption.pack(side='left',fill='x',expand=True)
        caption.bind('<Configure>',lambda event:caption.configure(wraplength=max(150,event.width-7)))
        _WorkbenchTooltip(run,'Energy curves runs the energy range at the selected c. Energy maps runs the energy and c grid. Shortcut F5.')
        _WorkbenchTooltip(plan,'Check the workload and reusable cache entries for the selected energy view.')
        _WorkbenchTooltip(setup,'Open detailed tracer, sampling, optics, source and worker settings.')

    def _set_home_pgm_available(self, available):
        _, button, description, _, _ = self._home_tasks['monodesign']
        button.configure(state='normal' if available else 'disabled')
        description.configure(text=(
            'Find the operating range of the monochromator.' if available else
            'MonoDesign currently supports PGM beamlines.'
        ))

    def _build_home_beamline(self, parent):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        hero = self._home_beamline_panel = tk.Frame(parent, bg=paint.PANEL, padx=18, pady=14,
            highlightthickness=1, highlightbackground=paint.GRID)
        hero.pack(fill='x', pady=(0, 16))
        header = tk.Frame(hero, bg=paint.PANEL)
        header.pack(fill='x', pady=(0, 10))
        self._home_beamline_action = ttk.Button(header, style='Compact.TButton')
        identity = tk.Frame(header, bg=paint.PANEL)
        identity.pack(side='left', fill='x', expand=True)
        self._home_beamline_kicker = tk.Label(identity, text='Active beamline', bg=paint.PANEL, fg=paint.AMBER,
                                             anchor='w', font=(self.font,10,'bold'))
        self._home_beamline_kicker.pack(fill='x')
        self._home_beamline_title = tk.Label(identity, bg=paint.PANEL, fg=paint.INK, anchor='w',
                                           justify='left', font=(self.font,21,'bold'))
        self._home_beamline_title.pack(fill='x', pady=(2, 1))
        self._home_beamline_summary = tk.Label(identity, bg=paint.PANEL, fg=paint.MUTED, anchor='w',
                                             justify='left', font=(self.font,10))
        self._home_beamline_summary.pack(fill='x')
        def wrap_identity(event):
            self._home_beamline_title.configure(wraplength=event.width)
            self._home_beamline_summary.configure(wraplength=event.width)

        identity.bind('<Configure>', wrap_identity)
        self._home_open_rml = ttk.Button(hero, text='Open RML…', style='Run.TButton',
                                         padding=(28,12), command=lambda: self._beamline_open.invoke())
        self._home_schematic_box = tk.Frame(hero, bg=paint.BASE)
        diagram = Figure(figsize=(5,1.42), dpi=100, facecolor=paint.BASE)
        self._home_schematic = FigureCanvasTkAgg(diagram, master=self._home_schematic_box)
        widget = self._home_schematic.get_tk_widget()
        widget.pack(fill='x')
        widget.bind('<Configure>', self._queue_home_schematic, add='+')
        widget.bind('<Map>', self._queue_home_schematic, add='+')
        self._home_schematic.mpl_connect('pick_event', self._open_home_element)
        self._home_schematic.mpl_connect('motion_notify_event', self._home_schematic_cursor)
        footer = tk.Frame(self._home_schematic_box, bg=paint.BASE, padx=10, pady=4)
        footer.pack(fill='x')
        for caption, side in (('Schematic side view · RML reference · Not to scale','left'),
                              ('Select an element for its parameters','right')):
            tk.Label(footer, text=caption, bg=paint.BASE, fg=paint.MUTED,
                     font="TkDefaultFont").pack(side=side)
        self._home_schematic_job = None
        self._home_schematic_revision = None
        self._home_schematic_layout = None
        self._home_schematic_size = None
        return hero

    def _refresh_home_beamline(self, document, mono):
        if not document:
            self._home_beamline_title.configure(text='No beamline selected')
            self._home_beamline_summary.configure(text='Open an RML file or choose a saved beamline from the header.')
            self._home_beamline_action.pack_forget()
            self._home_schematic_box.pack_forget()
            self._home_open_rml.pack(anchor='w', pady=(3,8))
            self._home_schematic_revision = self._home_schematic_layout = None
            self._home_schematic_size = None
        else:
            summary = document['summary']
            filename = summary['filename']
            group = self._beamline_group.get()
            source = _sr_source_name(document.get('source') or {}) or summary.get('source')
            details = [filename if group else None, f'{source} source' if source else None,
                       mono, f"{len(document['components'])} elements"]
            density = summary.get('line_density_l_mm')
            if density:
                details.append(f'{density} lines/mm')
            self._home_beamline_title.configure(text=group or Path(filename).stem)
            self._home_beamline_summary.configure(text=' · '.join(str(item) for item in details if item))
            self._home_open_rml.pack_forget()
            self._home_beamline_action.configure(text='Open Side view', command=self._open_home_sideview)
            self._home_beamline_action.pack(side='right', padx=(12,0), anchor='n', before=self._home_beamline_title.master)
            self._home_schematic_box.pack(fill='x')
            self._queue_home_schematic()
        self.root.after_idle(self._layout_home_tiles)

    def _queue_home_schematic(self, _event=None):
        if self._home_schematic_job is not None:
            self.root.after_cancel(self._home_schematic_job)
        self._home_schematic_job = self.root.after(70, self._draw_home_schematic)

    def _draw_home_schematic(self):
        self._home_schematic_job = None
        canvas = self._home_schematic
        widget = canvas.get_tk_widget()
        document = self._scan_rml_document()
        width, height = widget.winfo_width(), widget.winfo_height()
        if not document or not widget.winfo_viewable() or min(width,height) < 60:
            return
        revision = (document['summary']['path'], document.get('rml_sha256') or id(document))
        if revision != self._home_schematic_revision:
            try:
                self._home_schematic_layout = build_beamline_layout(document, schematic=True)
            except (ValueError, KeyError, TypeError):
                self._home_schematic_layout = {'components': []}
            self._home_schematic_revision = revision
            self._home_schematic_size = None
        size = width, height, canvas.figure.dpi
        if size != self._home_schematic_size:
            canvas.figure.set_size_inches(width / size[2], height / size[2], forward=False)
            build_schematic_figure(self._home_schematic_layout, figure=canvas.figure, compact=True)
            self._home_schematic_size = size
            canvas.draw_idle()

    def _home_schematic_cursor(self, event):
        axis = event.inaxes
        interactive = axis is not None and any(
            artist.pickable() and artist.contains(event)[0] for artist in (*axis.texts, *axis.lines)
        )
        widget = self._home_schematic.get_tk_widget()
        cursor = 'hand2' if interactive else ''
        if widget.cget('cursor') != cursor:
            widget.configure(cursor=cursor)

    def _open_home_element(self, event):
        if event.mouseevent.button != 1:
            return
        document = self._scan_rml_document()
        index = int(event.artist.get_label()) - 1
        if document and 0 <= index < len(document['components']):
            self.right_tabs.select(self.tabs['rml'])
            self._beamline_view.set('schematic')
            self._show_beamline_view()
            self._set_beamline_element(index, document['components'][index])

    def _open_home_sideview(self):
        self.sideview_source.set('Current input RML')
        self.sideview_beam_mode.set('Schematic')
        self.sideview_scope.set('Whole beamline')
        self.right_tabs.select(self.tabs['sideview'])
        self._sideview_changed()

    def _build_home_hall(self, body):
        from PIL import Image, ImageTk
        from .bessy import CATALOG

        def open_hall(number=None):
            self.bessy.choose(number)
            self._nav_open('bessy')

        tile = self.bessy_tile = tk.Frame(body, bg=paint.PANEL, padx=18, pady=14, cursor='hand2',
                                          takefocus=True, highlightthickness=1,
                                          highlightbackground=paint.GRID, highlightcolor=paint.AMBER)
        tile.pack(fill='x', pady=(0,16))
        preview = self.bessy.image.copy()
        size = round(232*self._ui_scale)
        preview.thumbnail((size, size), Image.Resampling.LANCZOS)
        self._hall_thumbnail = ImageTk.PhotoImage(preview, master=tile)
        plan = tk.Label(tile, image=self._hall_thumbnail, bg=paint.PANEL, bd=0, padx=0, pady=0)
        plan.pack(side='left', padx=(0,24))
        info = tk.Frame(tile, bg=paint.PANEL)
        info.pack(side='left', fill='x', expand=True)
        tk.Label(info, text='Experimental hall', bg=paint.PANEL, fg=paint.AMBER,
                 font=(self.font,10,'bold')).pack(anchor='w')
        tk.Label(info, text='BESSY II', bg=paint.PANEL, fg=paint.INK,
                 font=(self.font,22,'bold')).pack(anchor='w')
        summary = tk.Label(info, text='Find a beamline or branch and open its RML file.',
                           bg=paint.PANEL, fg=paint.MUTED, justify='left', font=(self.font,10))
        summary.pack(anchor='w', pady=(0,12))
        info.bind('<Configure>', lambda e: summary.configure(wraplength=max(140, e.width-12)))
        for part in (tile, plan, info, *info.winfo_children()):
            part.bind('<Button-1>', lambda e: open_hall())
        for event in ('<Return>', '<space>'):
            tile.bind(event, lambda e: open_hall())
        ttk.Button(info, text='Open hall plan   →', style='Run.TButton',
                   padding=(20,9), command=open_hall).pack(anchor='w')
        quick = tk.Frame(tile, bg=paint.PANEL, cursor='arrow')
        tk.Label(quick, text='Choose your section', bg=paint.PANEL, fg=paint.INK,
                 font=(self.font,11,'bold')).grid(row=0, column=0, columnspan=8, sticky='w', pady=(0,6))
        for number in CATALOG:
            row, col = divmod(number-1, 8)
            button = ttk.Button(quick, text=str(number), width=3, padding=(7,7),
                                cursor='hand2', command=lambda n=number: open_hall(n))
            button.grid(row=row+1, column=col, padx=3, pady=3)

        def fit(event):
            room = event.width - plan.winfo_reqwidth() - quick.winfo_reqwidth()
            if room > max(310, 355*self._ui_scale):
                quick.pack(side='right', before=info, padx=(10,14))
            else:
                quick.pack_forget()

        tile.bind('<Configure>', fit)
        return tile

    def _build_dashboard_tab(self):
        form = _WorkbenchScrollForm(self.tabs['dashboard'], auto_hide_scrollbar=True)
        form.frame.configure(style='Design.Surface.TFrame')
        form.frame.pack(fill='both', expand=True)
        form.canvas.configure(background=self.BG)
        body = form.body
        body.configure(style='Design.Surface.TFrame', padding=(24, 18, 24, 20))
        tile = self._build_home_hall(body)
        hero = self._build_home_beamline(body)
        heading = ttk.Label(body, text='Calculations', style='HomeHeading.TLabel')
        heading.pack(fill='x', pady=(0, 14))
        task_list = tk.Frame(body, bg=self.BG)
        task_list.pack(fill='x')
        tasks = (
            ('source', 'Source radiation', 'Calculate spectra, harmonics and source profiles.',
             'Internal source model · RayUI optional'),
            ('energy', 'Performance', 'Map photon flux, resolution and focus across energy.',
             'Internal tracer · RayUI optional'),
            ('monodesign', 'MonoDesign', 'Find the operating range of the monochromator.',
             'Optical model · Internal beam profile'),
            ('heatload', 'Heatload', 'Calculate absorbed power and thermal deformation.',
             'Internal tracer · FEM'),
            ('broadband', 'Broadband Calculation', 'Trace spectra and footprints throughout the beamline.',
             'Internal tracer'),
            ('misalignment', 'Misalignment', 'Compare alignment and slope errors at the sample.',
             'Internal preview and tracer'),
        )
        self._home_tasks = {}
        compact = False

        def fit_tile(card, title, detail, icon, method):
            layout = getattr(task_list, '_home_layout', None)
            if layout is None:
                return
            text_height = title.winfo_reqheight() + method.winfo_reqheight()
            padding = 2*int(card.cget('pady')) + 2*int(card.cget('highlightthickness'))
            if compact:
                requested = max(icon.winfo_reqheight(), text_height + 3) + padding
            else:
                requested = icon.winfo_reqheight() + text_height + detail.winfo_reqheight() + padding + 16
            height = max(layout[1], requested)
            if int(card.cget('height')) != height:
                card.configure(height=height)

        def wrap_tile(event, title, detail, icon, method):
            inset = 80 if compact else 48
            width = max(80, event.width-round(inset*self._ui_scale))
            title.configure(wraplength=width)
            detail.configure(wraplength=width)
            method.configure(wraplength=max(70, width-14))
            event.widget.after_idle(fit_tile, event.widget, title, detail, icon, method)

        accent, tint = paint.AMBER, paint.PANEL
        for key, title, description, engine_caption in tasks:
            card = tk.Frame(task_list, bg=tint, highlightthickness=1,
                            highlightbackground=paint.GRID, padx=17, pady=13)
            card.grid_propagate(False)
            card.columnconfigure(0, weight=1)
            icon = _dashboard_symbol(card, '2d' if key == 'energy' else key, accent, tint)
            icon.grid(row=0, column=0, sticky='w')
            link = tk.Button(card, text=title, command=lambda task=key: self.right_tabs.select(self.tabs[task]),
                font=(self.font,15,'bold'), anchor='w', justify='left', bg=tint, fg=paint.INK,
                activebackground=paint.SELECTED, activeforeground=accent, disabledforeground=paint.DISABLED,
                relief='flat', bd=0, padx=2, pady=2, highlightthickness=1,
                highlightbackground=tint, highlightcolor=accent, cursor='hand2', takefocus=True)
            link.grid(row=1, column=0, sticky='ew', pady=(6, 2))
            _WorkbenchTooltip(link, description)
            desc = tk.Label(card, text=description, bg=tint, fg=paint.MUTED,
                            anchor='w', justify='left', font=(self.font,10))
            desc.grid(row=2, column=0, sticky='ew', padx=3)
            method = tk.Label(card, text=engine_caption, bg=paint.FIELD, fg=paint.MUTED,
                              anchor='w', justify='left', font=(self.font,10,'bold'), padx=7, pady=3)
            method.grid(row=3, column=0, sticky='w', padx=3, pady=(8,0))
            card.bind('<Configure>', lambda event, title=link, detail=desc, symbol=icon, badge=method:
                      wrap_tile(event, title, detail, symbol, badge))
            for widget in (card, icon, desc, method):
                widget.bind('<Button-1>', lambda _event, button=link: button.invoke())
                widget.configure(cursor='hand2')
            link.bind('<Return>', lambda _event, button=link: (button.invoke(),'break')[1])
            self._home_tasks[key] = (card, link, desc, icon, method)

        def reflow_tasks(_event=None):
            nonlocal compact
            scale = self._ui_scale
            width = form.canvas.winfo_width() / scale
            columns = 3 if width >= 980 else 2 if width >= 570 else 1
            rows = math.ceil(len(tasks)/columns)
            available = form.canvas.winfo_height()/scale
            compact = available < 660
            chart = self._home_schematic.get_tk_widget()
            chart_height = round((132 if compact else 166)*scale)
            minimum = 88 if compact else 167
            height = min(195, max(minimum, (available-(hero.winfo_reqheight()+tile.winfo_reqheight())/scale-120)/rows-12))
            layout = columns, round(height*scale), max(24, round((32 if compact else 44)*scale)), compact, chart_height
            if getattr(task_list, '_home_layout', None) == layout:
                return
            task_list._home_layout = layout
            if int(chart.cget('height')) != chart_height:
                chart.configure(height=chart_height)
            hero.configure(pady=8 if compact else 14)
            hero.pack_configure(pady=(0, 10 if compact else 16))
            body.configure(padding=(24, 12 if compact else 18, 24, 12 if compact else 20))
            if compact:
                self._home_beamline_kicker.pack_forget()
            else:
                self._home_beamline_kicker.pack(fill='x', before=self._home_beamline_title)
            self._home_beamline_title.configure(font=(self.font,14 if compact else 18,'bold'))
            heading.configure(font=(self.font,14 if compact else 18,'bold'))
            heading.pack_configure(pady=(0, 8 if compact else 14))
            for col in range(3):
                task_list.columnconfigure(col, weight=int(col<columns), uniform='tasks' if col<columns else '')
            for index, (card, link, desc, icon, method) in enumerate(self._home_tasks.values()):
                card.configure(pady=4 if compact else 13)
                card.columnconfigure(0, weight=int(not compact))
                card.columnconfigure(1, weight=int(compact))
                card.rowconfigure(0, weight=0)
                icon.grid(rowspan=2 if compact else 1, padx=(0,10) if compact else (0,0))
                link.configure(font=(self.font,11 if compact else 13,'bold'))
                link.grid(row=0 if compact else 1, column=int(compact), pady=(0,0) if compact else (6,2))
                if compact:
                    desc.grid_remove()
                    method.grid(row=1, column=1, pady=(3,0))
                else:
                    desc.grid()
                    method.grid(row=3, column=0, pady=(8,0))
                icon.scale('all',0,0,layout[2]/int(icon.cget('width')),layout[2]/int(icon.cget('height')))
                icon.configure(width=layout[2],height=layout[2])
                fit_tile(card, link, desc, icon, method)
                card.grid(row=index//columns, column=index%columns, sticky='nsew',
                          padx=(0,12 if index%columns<columns-1 else 0), pady=(0,12))
        self._layout_home_tiles = reflow_tasks
        form.canvas.bind('<Configure>', reflow_tasks, add='+')
        hero.bind('<Configure>', reflow_tasks, add='+')
        reflow_tasks()

    def _build_execution_preset(self,parent,index):
        frame=ttk.Frame(parent,style='Card.TFrame')
        frame.grid(row=index*2,column=0,columnspan=2,sticky='ew',pady=(4,2))
        button=ttk.Button(frame,text='Enable adaptive Auto',command=self._optimize_execution)
        button.pack(side='left',fill='x',expand=True)
        self.config_buttons.append(button)
        _WorkbenchTooltip(button,
            'Enable Auto workers only. Use up to eight workers as a reference, bounded by CPU capacity. '
            'Try higher concurrency only with enough queued work and keep it only after comparable completed '
            'source work per wall second improves by at least 5%. Discard startup warm-up; return to the '
            'reference after a slower or inconclusive trial. No extra optical traces are started. '
            'Existing thread and process-restart settings are preserved. Disabled during a scan.')
        self.execution_preset_hint=tk.StringVar(value='Auto: up to 8 workers as reference; retain higher counts only after a measured gain.')
        ttk.Label(parent,textvariable=self.execution_preset_hint,style='Muted.TLabel',
            wraplength=375,justify='left').grid(row=index*2+1,column=0,columnspan=2,sticky='ew',pady=(0,4))

    def _optimize_execution(self):
        if getattr(self,'busy',False):return
        previous=getattr(self,'_suspend',False)
        self._suspend=True
        try:
            for key,value in (('max_ray_processes','0'),):
                if key in self.variables:self.variables[key].set(value)
        finally:self._suspend=previous
        self._input_changed('max_ray_processes')
        summary='Adaptive Auto enabled. Existing thread and process-restart settings retained.'
        if hasattr(self,'execution_preset_hint'):self.execution_preset_hint.set(summary)
        self._event_log(summary)

    def _build_execution_status(self,parent,index):
        box=ttk.Frame(parent,style='Card.TFrame')
        box.grid(row=index*2,column=0,columnspan=2,sticky='ew',pady=(2,8))
        box.columnconfigure(0,weight=1)
        header=ttk.Frame(box,style='Card.TFrame');header.grid(row=0,column=0,sticky='ew')
        self._execution_status_button=ttk.Button(header,text='▸ Live execution',command=self._toggle_execution_status)
        self._execution_status_button.pack(side='left',fill='x',expand=True)
        _WorkbenchTooltip(self._execution_status_button,
            'Auto uses up to eight workers as a reference and tests higher counts up to CPU capacity, '
            'keeping them only after comparable completed-work throughput improves by at least 5%. '
            'Manual keeps the requested '
            'worker target. Remaining work and measured CPU/RAM pressure can lower the current target. '
            'Worker pool counts Python control threads. Busy workers include preparation, loading and tracing; '
            'registered RAY clients are native process trees and may be loading, tracing or idle. '
            'CPU & memory counts the client trees and their Windows/Linux OS processes from one separate '
            'process sample; its CPU interval can differ in time from the live scheduler snapshot. '
            'Admission waits can mean paced startup '
            'or insufficient observed headroom; the reason and waiting packet sizes are shown separately. '
            'RSS is current measured resident process memory. Total forecast covers all admitted clients, '
            'including estimated later allocations. Resident peak guidance is adjusted to the actual '
            'ray count. Raw guide is the sum before forecast margins while retaining each live client\'s '
            'observed high-water; the displayed budget is actual available plus owned RSS minus keep-free '
            'headroom. The next waiting packet\'s raw guide is reported separately. These raw guides are '
            'provisional predictions, not measured current RSS. A closed large packet does not impose its '
            'full peak on every smaller new client. '
            'Windows private commit is kept separate from resident-memory guidance. The forecast is an '
            'estimate, not physically reserved RAM. A controlled check may admit one additional client '
            'when actual headroom permits; its reason remains visible. Provisional RSS guidance remains '
            'distinct from completed resident peaks, and the size estimate remains heuristic. Memory knowledge is '
            'retained across stages of this scan. Starts and growth pause under ordinary pressure; busy '
            'points finish before retirement. Sustained critical headroom can cancel one owned RAY client '
            'to release memory, preserving completed packets and requeuing its unfinished point. The '
            'interrupted native trace itself is not resumed. Suspending a process does not release its '
            'allocation. CPU 100% equals one logical CPU. Measurements are heuristic and '
            'cannot guarantee against arbitrary future allocation bursts. Inputs are fixed at Run.')
        self._execution_status_body=ttk.Frame(box,style='Card.TFrame',padding=(2,5,2,2))
        self._execution_status_open=False
        for variable,height,color in (
            (self.worker_live_counts,0,paint.AMBER),
            (self.worker_live_resources,0,paint.MUTED),
            (self.worker_live_reason,0,self.INK),
            (self.worker_latest_change,4,paint.AMBER),
            (self.ray_latest_change,5,paint.RED)):
            label=tk.Label(self._execution_status_body,textvariable=variable,height=height,
                bg=paint.PANEL,fg=color,font="TkDefaultFont",anchor='w',justify='left',wraplength=365,
                borderwidth=0,highlightthickness=0)
            label.pack(fill='x',pady=(0,3))
            label.bind('<Configure>',lambda event,widget=label:widget.configure(wraplength=max(150,event.width)))

    def _toggle_execution_status(self):
        self._set_execution_status_open(not getattr(self,'_execution_status_open',False))

    def _set_execution_status_open(self,opened):
        if not hasattr(self,'_execution_status_body'):return
        self._execution_status_open=bool(opened)
        self._execution_status_button.configure(text=('▾ ' if opened else '▸ ')+'Live execution')
        if opened:self._execution_status_body.grid(row=1,column=0,sticky='ew')
        else:self._execution_status_body.grid_remove()

    def _reset_execution_status(self):
        self._overview_index=-1
        self._paint_stages()
        self._execution_snapshot=None
        self._worker_trace_log_times={}
        self._last_ray_budget_signature=None
        self._execution_finished=False
        self._execution_outcome=None
        try:self._execution_initial_rays=int(self.variables['rays_per_point'].get())
        except (KeyError,TypeError,ValueError,AttributeError):self._execution_initial_rays=None
        for name,text in (('worker_live_counts','Starting scan · waiting for live worker counts.'),
                          ('worker_live_resources','Observed RAY CPU / RAM: —'),
                          ('worker_live_reason','Settings captured at Run; Auto adjusts during the batch.'),
                          ('worker_latest_change','Worker change: none reported yet.'),
                          ('ray_latest_change','Ray-budget change: none reported yet.')):
            if hasattr(self,name):getattr(self,name).set(text)
        self._set_execution_status_open(True)

    def _execution_status_event(self,event):
        previous=getattr(self,'_execution_snapshot',None)
        snapshot=dict(event)
        # The controller recommendation and hard ceiling are different from
        # its observed live pool size; none can replace another in the display.
        if 'recommended_workers' not in snapshot and 'target_workers' in snapshot:
            snapshot['recommended_workers']=snapshot['target_workers']
        if 'worker_limit' not in snapshot and 'ceiling_workers' in snapshot:
            snapshot['worker_limit']=snapshot['ceiling_workers']
        self._execution_snapshot=snapshot
        self._execution_finished=False
        counts,resources,reason=_workbench_execution_readout(snapshot)
        policy=snapshot.get('thread_policy') or snapshot.get('ray_thread_policy')
        if isinstance(policy,dict):
            policy=policy.get('label') or policy.get('description')
        if not policy:
            try:
                limit=snapshot.get('ray_threads_per_worker')
                if limit is None:limit=self.variables['ray_threads_per_worker'].get()
                limit=int(limit)
                policy='RAY threads: inherited environment' if limit==0 else f'RAY OpenMP thread cap / worker: {limit}'
            except (KeyError,TypeError,ValueError,AttributeError):policy=None
        if policy:counts+='\n'+str(policy)
        for name,text in (('worker_live_counts',counts),('worker_live_resources',resources),('worker_live_reason',reason)):
            if hasattr(self,name):getattr(self,name).set(text)
        changed=previous is None or any(previous.get(key)!=snapshot.get(key)
            for key in ('pool_size','worker_limit','recommended_workers','pause_new_launches','ram_worker_limit','worker_decision'))
        if changed:
            def transition(key):
                before='initial' if previous is None else str(previous.get(key,'—'))
                return before+' → '+str(snapshot.get(key,'—'))
            detail=(f'Pool {transition("pool_size")} · limit {transition("worker_limit")}\n'
                    f'Recommended {transition("recommended_workers")} · {reason}')
            if hasattr(self,'worker_latest_change'):
                self.worker_latest_change.set('Workers ['+_gui_datetime.now().strftime('%H:%M:%S')+']\n'+detail)
            self._event_log('Worker allocation: '+detail.replace('\n',' · '))

    def _ray_budget_event(self,event):
        previous=event.get('previous_rays',event.get('old_rays'))
        current=event.get('new_rays',event.get('number_rays'))
        signature=(event.get('worker_id'),event.get('energy_eV'),event.get('cff'),event.get('harmonic'),previous,current,event.get('reason'))
        if signature==getattr(self,'_last_ray_budget_signature',None):return
        self._last_ray_budget_signature=signature
        def number(value):
            try:return f'{int(value):,}'
            except (TypeError,ValueError,OverflowError):return 'initial' if value is None else str(value)
        try:worker=event.get('worker_label') or f'W{int(event["worker_id"])+1:02d}'
        except (KeyError,TypeError,ValueError):worker='Worker —'
        def coordinate(key):
            try:return f'{float(event[key]):g}'
            except (KeyError,TypeError,ValueError):return '—'
        try:harmonic=f'H{int(event["harmonic"]):02d}'
        except (KeyError,TypeError,ValueError):harmonic='H—'
        where=f'{worker} · E={coordinate("energy_eV")} eV · c={coordinate("cff")} · {harmonic}'
        reason=str(event.get('reason') or 'Adaptive source-ray allocation')
        requested=event.get('requested_rays')
        initial=getattr(self,'_execution_initial_rays',None)
        if initial is None:
            try:initial=int(self.variables['rays_per_point'].get())
            except (KeyError,TypeError,ValueError,AttributeError):pass
        if previous is None and requested is not None and requested!=current:
            change=number(requested)+' requested → '+number(current)+' rays (initial)'
        elif previous is None and initial is not None and initial!=current:
            change=number(initial)+' initial setting → '+number(current)+' rays'
        else:
            change=number(previous)+' → '+number(current)+' rays'
        if hasattr(self,'ray_latest_change'):
            self.ray_latest_change.set('Rays ['+_gui_datetime.now().strftime('%H:%M:%S')+'] · '+change+'\n'+where+'\n'+reason)
        self._event_log('Ray budget: '+change+' · '+where+' · '+reason)

    def _finish_execution_status(self):
        snapshot=getattr(self,'_execution_snapshot',None)
        self._execution_finished=True
        outcome=getattr(self,'_execution_outcome',None)
        terminal=outcome if outcome in ('completed','cancelled','failed') else 'stopped'
        if snapshot:
            counts,resources,_reason=_workbench_execution_readout(snapshot,finished=True,outcome=outcome)
            if snapshot.get('ray_threads_per_worker') is not None:
                limit=int(snapshot['ray_threads_per_worker'])
                counts+='\nLast RAY OpenMP cap / worker: '+('inherited' if limit==0 else str(limit))
            if hasattr(self,'worker_live_counts'):self.worker_live_counts.set(counts)
            if hasattr(self,'worker_live_resources'):self.worker_live_resources.set(resources)
            if hasattr(self,'worker_live_reason'):self.worker_live_reason.set(f'Scan {terminal}. Latest allocation changes are retained below.')
        elif hasattr(self,'worker_live_counts'):
            self.worker_live_counts.set(f'Scan {terminal} · no active jobs or RAY workers.')

    def _parameter_variable(self,spec):
        key,kind=spec['key'],spec.get('kind','str')
        if key not in self.variables:
            value=spec.get('default',DEFAULT_CONFIG.get(key,''))
            variable=(tk.BooleanVar(value=bool(value)) if kind=='bool' else
                      tk.StringVar(value=self._format_value(value)))
            self.variables[key]=variable
            variable.trace_add('write',lambda *_,k=key:self._input_changed(k))
        return self.variables[key]

    def _add_parameter_section(self,parent,index,title,specs):
        box=ttk.Frame(parent,style='Card.TFrame')
        box.grid(row=index*2,column=0,columnspan=2,sticky='ew',pady=(12,3))
        body = self._parameter_panel(box, title, 'grid' if title=='Survey refinement' else 'settings', scroll=True)
        body.columnconfigure(0, weight=0, minsize=144)
        body.columnconfigure(1, weight=1)
        first_row=1
        if title=='Scan and optics':
            label=ttk.Label(body,text='Scan tracer',style='Card.TLabel')
            label.grid(row=0,column=0,sticky='w')
            self.setup_engine=ttk.Combobox(body,textvariable=self.scan_engine,
                values=(_SCAN_RAY,_SCAN_INTERNAL),state='readonly',width=19)
            self.setup_engine.grid(row=0,column=1,sticky='w')
            _parameter_help(self.setup_engine,_SCAN_ENGINE_HELP,label)
            body._workbench_scroll_form.bind_combobox(self.setup_engine)
        elif title=='Workers and recovery':
            self._build_execution_status(body,1)
            self._build_execution_preset(body,2)
            first_row=3
            specs=sorted(specs,key=lambda row:{'max_ray_processes':0,'ray_threads_per_worker':1}.get(row['key'],2))
        for row,spec in enumerate(specs,start=first_row):
            self._add_field(body,row,spec)
        return box

    def _add_field(self, parent, index, spec):
        key, kind = spec['key'], spec.get('kind','str')
        label_box = ttk.Frame(parent,style='Card.TFrame')
        label_box.grid(row=index*2,column=0,sticky='ew',pady=(9,3),padx=(0,8))
        label_box.columnconfigure(0,weight=1)
        label = ttk.Label(label_box,text=spec.get('label',key),style='Card.TLabel',
                          wraplength=132,justify='left',anchor='w')
        label.grid(row=0,column=0,sticky='ew')
        label.bind('<Configure>',lambda event,widget=label:widget.configure(wraplength=max(80,event.width-2)))
        self.labels[key] = label
        variable = self._parameter_variable(spec)
        choices = spec.get('choices')
        frame = ttk.Frame(parent, style='Card.TFrame')
        frame.grid(row=index*2, column=1, sticky='ew', pady=(7,2))
        frame.columnconfigure(0, weight=1)
        if kind == 'bool':
            editor = ttk.Checkbutton(frame, variable=variable)
        elif choices or key == 'exit_slit_element':
            editor = ttk.Combobox(frame, textvariable=variable, values=choices, state='readonly', width=14)
            scroll_form = getattr(parent,'_workbench_scroll_form',None)
            if scroll_form is not None:
                scroll_form.bind_combobox(editor)
        else:
            editor = ttk.Entry(frame, textvariable=variable, width=13)
        editor.grid(row=0, column=0, sticky='ew')
        self.editors[key] = editor
        self._field_widgets[key] = (label_box, frame)
        if key == 'c_values':
            bar = ttk.Scrollbar(frame, orient='horizontal', command=editor.xview)
            bar.grid(row=1, column=0, sticky='ew')
            def scroll_range(first, last):
                bar.set(first, last)
                if float(first) > 0. or float(last) < 1.:
                    bar.grid()
                else:
                    bar.grid_remove()
            editor.configure(xscrollcommand=scroll_range)
        if key=='rays_per_point' and 'adaptive_rays' in self.variables:
            editor.configure(width=10)
            adaptive=ttk.Checkbutton(frame,text='Adaptive',variable=self.variables['adaptive_rays'])
            adaptive.grid(row=0,column=1,padx=(4,0))
            self.editors['adaptive_rays']=adaptive
            adaptive_spec=next(s for s in PARAMETER_SCHEMA if s['key']=='adaptive_rays')
            _WorkbenchTooltip(adaptive,adaptive_spec['help'])
            self.ray_pilot_hint=tk.StringVar(value='')
            self._ray_pilot_label=ttk.Label(parent,textvariable=self.ray_pilot_hint,style='Muted.TLabel',
                wraplength=375,justify='left')
            self._ray_pilot_label.grid(row=index*2+1,column=0,columnspan=2,sticky='ew',pady=(0,3))
        if key=='max_ray_processes':
            editor.configure(width=9)
            self._auto_worker_button=ttk.Button(frame,text='Auto',width=7,command=self._auto_workers)
            self._auto_worker_button.grid(row=0,column=1,padx=(4,0))
            self.worker_hint=tk.StringVar(value='Auto selects workers from available CPU and memory.')
            ttk.Label(parent,textvariable=self.worker_hint,style='Muted.TLabel',
                      wraplength=375,justify='left').grid(row=index*2+1,column=0,columnspan=2,sticky='ew',pady=(0,3))
        if key=='survey_initial_ray_points':
            self.survey_start_hint=tk.StringVar(value='Initial optical support is estimated from the scan settings below.')
            caption=ttk.Label(parent,textvariable=self.survey_start_hint,style='Muted.TLabel',
                wraplength=375,justify='left')
            caption.grid(row=index*2+1,column=0,columnspan=2,sticky='ew',pady=(0,3))
            caption.bind('<Configure>',lambda event,widget=caption:
                widget.configure(wraplength=max(100,event.width-4)))
        if key in self.RML_CONTROL_FIELDS:
            button = ttk.Button(frame,text='RML',width=4,
                                command=lambda k=key:self._restore_rml_control(k))
            button.grid(row=0,column=1,padx=(4,0))
            self.rml_restore_buttons[key] = button
            hint_variable = tk.StringVar(value='Read from the selected beamline RML.')
            self.rml_control_hints[key] = hint_variable
            ttk.Label(parent,textvariable=hint_variable,style='Muted.TLabel',
                      wraplength=375,justify='left').grid(
                          row=index*2+1,column=0,columnspan=2,sticky='ew',pady=(0,1))
            editor.bind('<FocusOut>',lambda event:self._refresh_pgm_controls(),add='+')
        if kind == 'path' or key in ('rml_path','ray_executable','output_dir','diode_dir'):
            button = ttk.Button(frame, text='…', width=3, command=lambda k=key: self._browse(k))
            button.grid(row=0, column=1, padx=(4,0))
            self.browse_buttons[key] = button
            if not hasattr(self,'path_hints'):self.path_hints={}
            if not hasattr(self,'path_hint_labels'):self.path_hint_labels={}
            path_hint=tk.StringVar(value=_workbench_path_caption(variable.get()))
            self.path_hints[key]=path_hint
            caption=ttk.Label(parent,textvariable=path_hint,style='Muted.TLabel',
                wraplength=300,justify='left',anchor='w')
            caption.grid(row=index*2+1,column=0,columnspan=2,sticky='ew',pady=(0,4))
            caption.bind('<Configure>',lambda event,widget=caption:
                widget.configure(wraplength=max(100,event.width-4)))
            self.path_hint_labels[key]=caption
            # A variable trace also runs while _set_config suspends scan-input
            # callbacks, so load/defaults and file pickers cannot leave stale paths.
            variable.trace_add('write',lambda *_args,value=variable,hint=path_hint:
                hint.set(_workbench_path_caption(value.get())))
        hint = spec.get('help','')
        if hint:
            _parameter_help(editor,hint,label)
            if key=='rays_per_point': self._native_ray_count_help=hint

    def _build_c_range(self, parent):
        labels=('c start','c stop','c step')
        hints=('First PGM c in the grid. Must be greater than 1.',
               'Upper c boundary. The last grid value is the last full step at or below it.',
               'Spacing of the base grid outside the Bragg refinement. Enter a positive step to replace a custom list. '
               'Energy maps uses the edited c range for Preview workload and Run scan.')
        fields = ttk.Frame(parent, style='Card.TFrame')
        fields.pack(fill='x')
        for column,(title,variable,hint) in enumerate(zip(labels,self._c_range_inputs,hints)):
            fields.columnconfigure(column,weight=1,uniform='c')
            label=ttk.Label(fields,text=title,style='Card.TLabel')
            label.grid(row=0,column=column,sticky='w')
            entry=ttk.Entry(fields,textvariable=variable,width=5)
            entry.grid(row=1,column=column,sticky='ew',padx=(0,5))
            _parameter_help(entry,hint,label)
            self.energy_grid_entries.append(entry)
            self._scan_input_fields[('c_start', 'c_stop', 'c_step')[column]] = entry
        ttk.Label(parent,textvariable=self._c_range_caption,style='Muted.TLabel').pack(anchor='w',pady=(2,0))

    def _c_range_edited(self,*_):
        if not self._suspend:
            self._c_range_pending=True
            self._c_range_caption.set('Range applies to next grid scan')
            self._sync_grid_detail()
            if getattr(self, '_mono_design', None) is not None:
                self._mono_design._sync_states()

    def _apply_pending_c_range(self):
        if not self._c_range_pending or self._dcm_scan():
            return
        cfg=validate_config(dict(self._checked_scan_grid(self._raw_config()),c_values=[1.5]))
        self.variables['c_values'].set(self._format_value(self._pending_c_factors(cfg)))

    def _pending_c_factors(self,cfg):
        intervals=(cfg['energy_max_ev']-cfg['energy_min_ev'])/cfg['energy_step_ev']
        start, stop, step = (_energy_input_number(variable.get(), key, label, above=minimum)
                             for variable, key, label, minimum in zip(
                                 self._c_range_inputs, ('c_start','c_stop','c_step'),
                                 ('a starting c', 'a final c', 'a c step'), (1., 1., 0.)))
        if stop < start:
            raise _EnergyInputError('c_stop', 'c stop must be at least c start.')
        return c_factors_from_range(start, stop, step, energy_points=math.floor(intervals+1.e-12)+1)

    def _set_c_range_inputs(self):
        try:
            values = _as_sequence(self.variables['c_values'].get(),float)
        except ValueError:
            values = []
        spacing = np.diff(values)
        regular = (len(spacing) and np.allclose(spacing[:-1],spacing[0],rtol=1.e-9,atol=1.e-12)
                   and 0. < spacing[-1] <= spacing[0]+1.e-10)
        step = f'{spacing[0]:.12g}' if regular else ''
        endpoints=(f'{values[0]:.12g}',f'{values[-1]:.12g}') if values else ('','')
        previous=self._suspend
        self._suspend=True
        try:
            for variable,value in zip(self._c_range_inputs,(*endpoints,step)):
                variable.set(value)
        finally:
            self._suspend=previous
        self._c_range_pending=False
        self._c_range_caption.set(f'{len(values):,} c values' if step or len(values)==1 else
                                  f'Custom c list · {len(values):,} values' if values else 'Invalid custom c list')

    def _apply_scan_sampling(self,event=None):
        count=_SCAN_SAMPLING_PRESETS.get(self.scan_sampling.get())
        if count is None or self.busy:
            return
        previous=self._suspend
        self._suspend=True
        adjusted=False
        try:
            self.variables['rays_per_point'].set(str(count))
            if self.variables['adaptive_rays'].get():
                for key,limit in (('adaptive_min_rays',min),('adaptive_max_rays',max)):
                    variable=self.variables[key]
                    try:
                        current=float(variable.get())
                    except ValueError:
                        continue
                    if math.isfinite(current) and limit(current,count)!=current:
                        variable.set(str(count))
                        adjusted=True
        finally:
            self._suspend=previous
        self._input_changed('rays_per_point')
        if adjusted:
            self.status.set('Adjusted the adaptive limits to include the selected starting count.')

    def _apply_scan_grid_detail(self,event=None):
        if self.busy:
            return
        preset = _SCAN_GRID_PRESETS.get(self.scan_grid_detail.get())
        self._grid_custom_selected = preset is None
        if preset is None:
            self._sync_grid_detail()
            return
        energy_step,c_step,wing_span,wing_step = preset
        start,stop = (variable.get() for variable in self._c_range_inputs[:2])
        try:
            raw = self._raw_config()
            energy_count = max(1,1+math.floor((float(raw['energy_max_ev'])-float(raw['energy_min_ev']))/energy_step))
            factors = c_factors_from_range(start,stop,c_step,energy_points=energy_count,include_stop=True)
        except (ValueError,TypeError,OverflowError) as error:
            self._sync_grid_detail()
            self.status.set(f'Grid detail requires valid energy and c limits. {error}')
            return
        previous = self._suspend
        self._suspend = True
        try:
            for key, value in (('energy_step_ev',energy_step),('ml_bragg_wing_span_c',wing_span),
                               ('ml_bragg_wing_step_c',wing_step)):
                self.variables[key].set(str(value))
            self.variables['c_values'].set(self._format_value(factors))
        finally:
            self._suspend = previous
        self._input_changed('c_values')

    def _sync_grid_detail(self):
        controls = self._pgm_controls
        document = self._scan_rml_document()
        ml = self.scan_engine.get()==_SCAN_INTERNAL and bool(document and _heat_ml_pair(document))
        available = ml or bool(controls.get('pgm_available') and controls.get('grating_name'))
        raw = self._raw_config()
        try:
            current = (float(raw['energy_step_ev']),float(self._c_range_inputs[2].get()),
                       float(raw['ml_bragg_wing_span_c']),float(raw['ml_bragg_wing_step_c']))
        except (ValueError,TypeError):
            current = ()
        fields = slice(None) if ml else slice(0,2)
        detail = next((name for name,limits in _SCAN_GRID_PRESETS.items()
                       if current[fields]==limits[fields]),'Custom')
        if self._grid_custom_selected:
            detail = 'Custom'
        self.scan_grid_detail.set(detail)
        self.scan_grid_selector.configure(state='readonly' if available and not self.busy else 'disabled')
        show_guide = ml and str(raw['mode']).upper()=='SURVEY'
        if show_guide:
            if not self._ml_guide_button.winfo_manager():
                self._ml_guide_button.pack(anchor='w',pady=(2,0))
            self._ml_guide_button.configure(state='disabled' if self.busy else 'normal')
        else:
            self._ml_guide_button.pack_forget()
        if ml and detail=='Custom' and self._energy_result_view.get() == 'map':
            self._custom_bragg_row.pack(fill='x',before=self._grid_point_row)
        else:
            self._custom_bragg_row.pack_forget()

    def _auto_workers(self):
        self.variables['max_ray_processes'].set('0')

    def _update_worker_hint(self,raw):
        if not hasattr(self,'worker_hint'):
            return
        try:
            requested_value=raw.get('max_ray_processes',0)
            requested=0 if requested_value is None else int(requested_value)
            if requested<0:raise ValueError('Worker limit must be nonnegative.')
            self._auto_worker_button.configure(text='Auto ✓' if requested==0 else 'Auto')
            if getattr(self,'busy',False) and getattr(self,'_worker_initial_hint',None):
                self.worker_hint.set(self._worker_initial_hint)
                return
            selector=globals().get('worker_selection_info')
            if selector is None:
                self.worker_hint.set('Auto requests the available physical CPU cores when the scan starts.')
                return
            if requested==0 and self.scan_engine.get()==_SCAN_INTERNAL:
                info=_internal_worker_selection(raw)
                start=min(8,info['count'],info['advisory_memory_limit'] or info['count'])
                self.worker_hint.set(f"Auto startup estimate: {start} workers · CPU ceiling {info['count']}. "
                                     "Internal updates its RAM limit during the scan and tests throughput.")
                self._worker_initial_hint=self.worker_hint.get()
                return
            info=selector(raw)
            label='Auto' if requested==0 else 'Manual'
            measured=info.get('admission_policy')=='measured' or info.get('memory_admission_policy')=='measured'
            prefix='Startup target' if measured else 'Initial estimate'
            if requested==0 and measured:
                message=(f'Auto reference: {min(8,int(info["count"]))} workers · CPU ceiling: {int(info["count"])}. '
                         'Higher counts require a measured scan-throughput gain.')
            else:message=f'{prefix} — {label}: {int(info["count"])} workers · {info.get("reason","")}'
            self._worker_initial_hint=message
            self.worker_hint.set(message)
        except (TypeError,ValueError,KeyError,OverflowError):
            self._auto_worker_button.configure(text='Auto')
            self.worker_hint.set('Enter a positive worker limit, or choose Auto.')

    def _update_adaptive_pilot_hint(self,raw):
        if not hasattr(self,'ray_pilot_hint'):return
        adaptive=bool(raw.get('adaptive_rays',False))
        if not adaptive:
            self.ray_pilot_hint.set('')
            if hasattr(self,'_ray_pilot_label'):self._ray_pilot_label.grid_remove()
            return
        try:count=int(raw.get('rays_per_point'))
        except (TypeError,ValueError,OverflowError):count=0
        if self.scan_engine.get()==_SCAN_INTERNAL:
            message='Each point starts at this count. Extra samples are pooled. See Statistics and Run log for achieved uncertainty and stopping limits.'
        elif count>=1_000_000:
            message=(f'Large pilot: {count:,} rays. The first result can take longer; '
                     'Adaptive adjusts later budgets using observed statistics.')
        else:
            message=('Initial count is preserved. Actual ray changes appear in '
                     'Workers and recovery → Live execution and Run log.')
        self.ray_pilot_hint.set(message)
        if hasattr(self,'_ray_pilot_label'):self._ray_pilot_label.grid()

    @staticmethod
    def _format_value(value):
        if isinstance(value, (tuple,list)):
            return ', '.join(str(v) for v in value)
        return '' if value is None else str(value)

    def _set_config(self, config):
        previous = self._suspend
        self._suspend = True
        self._rml_auto_fields = {key for key in self.RML_CONTROL_FIELDS
                                 if self._is_rml_default(config.get(key))}
        for key, variable in self.variables.items():
            value = config.get(key, DEFAULT_CONFIG.get(key,''))
            if key=='max_ray_processes' and value is None:
                value=0
            variable.set(bool(value) if isinstance(variable, tk.BooleanVar) else self._format_value(value))
        current_path = ((getattr(self,'_heat_document',None) or {}).get('summary') or {}).get('path')
        requested_path = config.get('rml_path',DEFAULT_CONFIG['rml_path'])
        self._pending_front_settings = {}
        same_rml = current_path and requested_path and Path(current_path)==Path(requested_path)
        opening = getattr(self,'_heat_front',None) if same_rml else None
        for dim in ('width_mm','height_mm'):
            key = 'front_'+dim
            if key not in self.variables:
                continue
            value = config.get(key)
            if opening and self._is_rml_default(value):
                self.variables[key].set(repr(float(opening[dim])))
            elif not same_rml and not self._is_rml_default(value):
                self._pending_front_settings[dim] = self._format_value(value)
        if hasattr(self,'_c_range_inputs'):
            self._set_c_range_inputs()
        self._suspend = previous

    def _raw_config(self):
        config = {key: variable.get() for key, variable in self.variables.items()}
        summary = (self._scan_rml_document() or {}).get('summary',{})
        origin = summary.get('original_path')
        if origin and config.get('rml_path') and rml_path_key(config['rml_path']) == rml_path_key(origin):
            config['rml_path'] = summary['path']
        for key in getattr(self,'_rml_auto_fields',set()):
            if key in config:
                config[key] = None
        if 'exit_slit_element' in config:
            config['exit_slit_element'] = getattr(self,'_slit_choice_values',{}).get(
                config['exit_slit_element'],config['exit_slit_element'])
        opening = getattr(self,'_heat_front',None) if self._scan_rml_document() else None
        for dim in ('width_mm','height_mm'):
            key = 'front_'+dim
            if key not in config:
                continue
            value = config[key]
            if opening is None or self._is_rml_default(value):
                config[key] = None
                continue
            try:
                if float(value)==opening[dim]:
                    config[key] = None
            except ValueError:
                pass  # Keep the edited text for the configuration validator.
        return config

    @staticmethod
    def _is_rml_default(value):
        return value is None or str(value).strip().lower() in ('','none','off')

    def _scan_rml_document(self):
        # Compatibility with controller shells predating this separate input
        # binding; a deliberately empty input document must not use saved data.
        return (self._input_rml_document if hasattr(self,'_input_rml_document')
                else getattr(self,'rml_document',None))

    def _refresh_pgm_controls(self, fill_auto=True):
        variables = getattr(self,'variables',{})
        if not any(key in variables for key in self.RML_CONTROL_FIELDS):
            return
        inspector = globals().get('inspect_pgm_controls')
        document = self._scan_rml_document()
        selection = self._raw_config().get('exit_slit_element','')
        controls = (inspector(document,selection=selection)
                    if inspector is not None and isinstance(document,dict) else {})
        self._pgm_controls = controls
        if hasattr(self,'point_c') and document:
            identity=self.variables['rml_path'].get()
            if identity!=getattr(self,'_single_c_rml',None):
                reference=(document.get('summary') or {}).get('reference_c')
                self.point_c.set('' if reference is None else f'{float(reference):.12g}')
                self._single_c_rml=identity
        auto_fields = getattr(self,'_rml_auto_fields',set(self.RML_CONTROL_FIELDS))
        previous = getattr(self,'_suspend',False)
        self._suspend = True
        try:
            imported = {'grating_line_density_l_mm':controls.get('line_density_l_mm'),
                        'exit_slit_height_mm':controls.get('exit_slit_height_mm')}
            for key,value in imported.items():
                if key in variables and key in auto_fields and fill_auto:
                    variables[key].set('' if value is None else f'{float(value):.12g}')
            names = list(controls.get('exit_slit_candidates') or [])
            if not names:
                names = [candidate['name'] for candidate in controls.get('candidates',[])
                         if isinstance(candidate,dict) and candidate.get('name')]
            if 'exit_slit_element' in variables:
                # The first choice describes automatic detection regardless of
                # the currently selected explicit component.
                automatic_controls = (inspector(document,selection='')
                                      if selection and inspector is not None and isinstance(document,dict)
                                      else controls)
                chosen = automatic_controls.get('exit_slit_name')
                automatic = ('Automatic: '+str(chosen) if chosen else
                             'Automatic (choose a slit)' if automatic_controls.get('ambiguous') else
                             'Automatic (no exit slit)')
                while automatic in names:
                    automatic += ' (auto)'
                self._slit_choice_values = {automatic:''}
                variables['exit_slit_element'].set(automatic if not selection else selection)
                editor = getattr(self,'editors',{}).get('exit_slit_element')
                if editor is not None:
                    editor.configure(values=[automatic,*names])
                show_selector = (len(names)>1 or bool(selection) or bool(controls.get('selection_error')))
                for widget in getattr(self,'_field_widgets',{}).get('exit_slit_element',()):
                    widget.grid() if show_selector else widget.grid_remove()
                selector = getattr(self,'_beamline_slit_choice',None)
                if selector is not None:
                    selector.configure(values=[automatic,*names])
                    if show_selector:
                        selector.pack(side='left', before=self._beamline_archive_note
                                      if self._beamline_archive_note.winfo_manager() else None)
                    else:
                        selector.pack_forget()
            hints = getattr(self,'rml_control_hints',{})
            density = controls.get('line_density_l_mm')
            if controls.get('grating_name'):
                value_text = 'unavailable' if density is None else f'{float(density):.12g} lines/mm'
                density_hint = f'RML: {controls["grating_name"]} · {value_text}'
                if 'grating_line_density_l_mm' not in auto_fields:
                    density_hint += ' · edited'
            else:
                density_hint = ('DCM detected · grating line density and c factors do not apply.'
                                if controls.get('dcm_available') else 'Fixed RML optics · trace by energy without c.')
            if controls.get('exit_slit_name'):
                height = controls.get('exit_slit_height_mm')
                value_text = ('unavailable' if height is None else
                              f'{float(height):.12g} mm ({float(height)*1000:.12g} µm)')
                slit_hint = f'Element: {controls["exit_slit_name"]} · RML: {value_text}'
                if 'exit_slit_height_mm' not in auto_fields:
                    slit_hint += ' · edited'
            elif controls.get('selection_error'):
                slit_hint = str(controls['selection_error'])
            elif controls.get('ambiguous'):
                slit_hint = 'Several possible exit slits: choose the exit slit element.'
            else:
                slit_hint = 'No downstream exit slit defined · optional; scans run without one.'
            for key,hint in [('grating_line_density_l_mm',density_hint),
                             ('exit_slit_height_mm',slit_hint)]:
                if key in hints:
                    hints[key].set(hint)
        finally:
            self._suspend = previous

    def _restore_rml_control(self, key):
        if key not in self.RML_CONTROL_FIELDS or getattr(self,'busy',False):
            return
        if not hasattr(self,'_rml_auto_fields'):
            self._rml_auto_fields = set()
        self._rml_auto_fields.add(key)
        previous = getattr(self,'_suspend',False)
        self._suspend = True
        try:
            if key in self.variables:
                self.variables[key].set('')
        finally:
            self._suspend = previous
        self._refresh_pgm_controls()
        self._sync_activity()
        self._invalidate_sideview()
        if getattr(self,'result',None) is not None:
            self.dirty_caption.set('Settings changed · the displayed data still belongs to the previous scan.')
        if hasattr(self,'_settings_file'):
            self._persist_settings()

    def _build_footprint_controls(self, row):
        self._footprint_stage = tk.StringVar(value='Incoming')
        self._footprint_view = tk.StringVar(value='2D heatmap')
        self._footprint_colour = tk.StringVar(value='Linear')
        self._footprint_equal = tk.BooleanVar(value=False)
        self._footprint_full = tk.BooleanVar(value=False)
        self._footprint_hold = tk.BooleanVar(value=False)
        self._footprint_limit = None
        self._footprint_selectors = selectors = ttk.Frame(row, style='Card.TFrame')
        selectors.grid(row=0, column=2, sticky='ew')
        selectors.columnconfigure(1, weight=1)
        for column, title, var, width, tip in (
                (0, 'Element', self.point_element, 18, 'Select a saved footprint from this trace. Internal records every element with Trace point.'),
                (2, 'Stage', self._footprint_stage, 10, 'Only recorded stages are listed. Blocked means intercepted by a mask. '
                 'Absorbed accounts for all modelled diffraction orders. Outgoing follows the traced order.')):
            label = ttk.Label(selectors, text=title, style='Card.TLabel')
            label.grid(row=0, column=column, padx=(0,5))
            editor = ttk.Combobox(selectors, textvariable=var, width=width, state='disabled')
            editor.grid(row=0, column=column+1, sticky='ew', padx=(0,7))
            _parameter_help(editor, tip, label)
            editor.bind('<<ComboboxSelected>>', self._select_point_footprint)
            if column == 0:
                self._point_element_editor = editor
            else:
                self._stage_editor = editor
        self._footprint_tools = tools = ttk.Frame(row, style='Card.TFrame')
        tools.grid(row=2, column=0, columnspan=3, sticky='ew', pady=(5,0))
        tools, flags = self._toolbar_groups(tools)
        for var, values in ((self._footprint_view, ('2D heatmap','3D surface','3D footprint')),
                            (self._footprint_colour, ('Linear','Log','Power (0.5)'))):
            if var is self._footprint_colour:
                self._density_label = ttk.Label(tools, text='Z · colour', style='Card.TLabel')
                self._density_label.pack(side='left', padx=(3,5))
            editor = ttk.Combobox(tools, textvariable=var, values=values, state='readonly', width=max(map(len,values)))
            editor.pack(side='left', padx=(0,6))
            editor.bind('<<ComboboxSelected>>', self._select_point_footprint)
            if var is self._footprint_colour:
                _parameter_help(editor, 'Colour shows photon flux density in ph/s/mm². Power (0.5) uses a square root. '
                                'Local distances and 3D surface heights stay linear.', self._density_label)
        map_control(tools).pack(side='left')
        for label, var, tip in (
                ('Equal scales', self._footprint_equal, 'Use the same physical length per unit on X and Y or Z.'),
                ('Hold colour scale', self._footprint_hold, 'Use the current density maximum when comparing stages or elements.'),
                ('Full opening', self._footprint_full, 'Extend both axes to include the full opening, even for long narrow slits.')):
            button = ttk.Checkbutton(flags, text=label, variable=var, command=self._select_point_footprint)
            button.pack(side='left', padx=(0,6))
            _WorkbenchTooltip(button, tip)
            if var is self._footprint_full:
                self._full_opening_button = button
        self.scan_views['2d'].trace_add('write', self._sync_footprint_controls)
        self.scan_views['map'].trace_add('write', self._sync_energy_scale_controls)
        row.bind('<Configure>', self._layout_footprint_selectors, add='+')

    def _layout_footprint_selectors(self, _event=None):
        selectors = self._footprint_selectors
        row = selectors.master
        if not selectors.winfo_manager() or row.winfo_width() <= 1:
            return
        view = self.scan_view_choices['2d'][0]
        narrow = row.winfo_width() < view.winfo_reqwidth()+selectors.winfo_reqwidth()+view.winfo_x()+6
        if int(selectors.grid_info()['row']) != int(narrow):
            selectors.grid_configure(row=int(narrow), column=0 if narrow else 2,
                                     columnspan=2 if narrow else 1, pady=(4,0) if narrow else 0)
        row.columnconfigure(2, weight=int(not narrow))

    def _sync_footprint_controls(self, *_):
        self._sync_workspace_nav()
        self._sync_energy_scale_controls()
        if self._footprint_active() == bool(self._scan_range_row.winfo_manager()):
            self._clear_scan_input_error()
            self._sync_energy_scan_inputs()
        visible = self.scan_views['2d'].get() == _FOOTPRINT_VIEW
        row = self._footprint_selectors.master
        for widget in (self._footprint_selectors, self._footprint_tools):
            widget.grid() if visible else widget.grid_remove()
        if visible:
            self._layout_footprint_selectors()
            self._curve_header.pack_forget()
        elif not self._curve_header.winfo_manager():
            row.columnconfigure(2, weight=0)
            siblings = self._curve_header.master.pack_slaves()
            self._curve_header.pack(fill='x', **({'before':siblings[0]} if siblings else {}))
        if not visible:
            return
        point = ((self.result or {}).get('metadata') or {}).get('experiment_point') or {}
        saved = point.get('element_footprints', {})
        self._point_elements = {f"{int(i)+1} · {value['target']}": int(i)
                                for i, value in sorted(saved.items(), key=lambda pair:int(pair[0]))}
        options = ('Experiment (default)', *self._point_elements)
        if self.point_element.get() not in options:
            self.point_element.set(options[0])
        self._point_element_editor.configure(values=options, state='readonly' if saved else 'disabled')
        record = saved.get(str(self._point_elements.get(self.point_element.get())), point)
        # Mirrors and gratings use local X/Z. Reserve Z there for the spatial coordinate.
        self._density_label.configure(text='Density · colour' if record.get('local_vertical') == 'Z' else 'Z · colour')
        if record.get('thermal'):
            self._footprint_tools.grid_remove()
        primary = record.get('stream', 'recorded' if record is not point else 'incoming')
        stages = {primary, *record.get('streams', {})}
        options = tuple(s.capitalize() for s in ('incoming','absorbed','blocked','outgoing','recorded') if s in stages)
        if self._footprint_stage.get() not in options:
            self._footprint_stage.set(primary.capitalize())
        self._stage_editor.configure(values=options, state='readonly' if len(options)>1 else 'disabled')
        self._full_opening_button.state(['!disabled' if record.get('openings') else 'disabled'])

    def _select_point_footprint(self, _event=None):
        self._sync_footprint_controls()
        self.dirty['2d'] = True
        self._render_current()

    def _input_changed(self, key):
        if self._suspend:
            return
        if key in (*self.RML_CONTROL_FIELDS, 'front_width_mm', 'front_height_mm', 'rml_path',
                   'undulator_sync', 'undulator_offset_ev', 'harmonics', 'exit_slit_element'):
            self._mark_sideview_changed()
            if key in ('undulator_sync', 'undulator_offset_ev', 'grating_line_density_l_mm') and getattr(self,'_heat_result',None):
                self._heat_status.set('Inputs changed · recalculate Heatload and Broadband.')
        if key=='c_values' and hasattr(self,'_c_range_inputs'):
            self._set_c_range_inputs()
        if key in self.RML_CONTROL_FIELDS:
            if not hasattr(self,'_rml_auto_fields'):
                self._rml_auto_fields = set()
            value = self.variables[key].get()
            if self._is_rml_default(value):
                self._rml_auto_fields.add(key)
            else:
                self._rml_auto_fields.discard(key)
        if key == 'exit_slit_element':
            # A manual target change gets that component's own RML height;
            # loading a saved configuration is suspended and retains overrides.
            inspector = globals().get('inspect_pgm_controls')
            document = self._scan_rml_document()
            previous_target = getattr(self,'_pgm_controls',{}).get('exit_slit_name')
            selected_target = (inspector(document,selection=self._raw_config().get(key,''))
                               if inspector is not None and isinstance(document,dict) else {})
            if selected_target.get('exit_slit_name') != previous_target:
                if not hasattr(self,'_rml_auto_fields'):
                    self._rml_auto_fields = set()
                self._rml_auto_fields.add('exit_slit_height_mm')
        if key == 'rml_path':
            text = self.variables[key].get().strip()
            try:
                identity = os.path.normcase(str(Path(text).expanduser().resolve())) if text else None
            except OSError:
                identity = text
            if identity != getattr(self,'_pgm_rml_identity',None):
                self._rml_auto_fields = set(self.RML_CONTROL_FIELDS)
                self._pending_front_settings = {}
                self._input_rml_document = None
                previous = self._suspend
                self._suspend = True
                try:
                    for field in (*self.RML_CONTROL_FIELDS,'exit_slit_element'):
                        if field in self.variables:
                            self.variables[field].set('')
                finally:
                    self._suspend = previous
        if key in (*self.RML_CONTROL_FIELDS,'exit_slit_element','rml_path'):
            # An empty field is a valid mid-edit state. Refill from RML on
            # focus-out, rather than fighting Backspace/typing in the editor.
            self._refresh_pgm_controls(fill_auto=key not in self.RML_CONTROL_FIELDS)
            self._invalidate_sideview()
            if key == 'exit_slit_element' and hasattr(self,'_beamline_canvas'):
                self._draw_beamline_schematic()
            if key in ('exit_slit_height_mm','exit_slit_element') and getattr(self,'_heat_result',None):
                self._heat_status.set('Exit slit edited. Calculate again to update Heatload and Broadband.')
        if key in ('grating_line_density_l_mm','exit_slit_element','exit_slit_height_mm',
                   'front_width_mm','front_height_mm','output_dir'):
            self.dirty['source'] = True
        if key in ('front_width_mm','front_height_mm'):
            self._invalidate_sideview()
            if getattr(self,'_heat_result',None):
                self._heat_status.set('Aperture Unit edited. Calculate again to update Heatload and Broadband.')
        if self.result is not None:
            self.dirty_caption.set('Settings changed · the displayed data still belongs to the previous scan.')
        self._sync_activity()
        if self._settings_job:
            self.root.after_cancel(self._settings_job)
        self._settings_job = self.root.after(900,self._persist_settings)
        if key == 'rml_path':
            if self._rml_job:
                self.root.after_cancel(self._rml_job)
            self._rml_job = self.root.after(500, lambda: self._load_rml(show_error=False))

    def _sync_activity(self):
        self._sync_result_cache_buttons()
        if hasattr(self, '_misalignment_tab'):
            self._misalignment_tab.update_buttons()
        raw = self._raw_config()
        self._sync_map_refinement()
        sampling=next((name for name,count in _SCAN_SAMPLING_PRESETS.items()
                       if str(count)==str(raw.get('rays_per_point')).strip()),'Custom')
        self.scan_sampling.set(sampling)
        source_type = None
        document = self._scan_rml_document()
        if isinstance(document, dict):
            summary = document.get('summary', {})
            source_type = summary.get('source_type') if isinstance(summary, dict) else None
            source_type = source_type or document.get('source_type')
        try:
            activity = parameter_activity(raw, source_type=source_type)
        except (ValueError, TypeError, KeyError):
            activity = {key: True for key in self.variables}
        controls = getattr(self,'_pgm_controls',{})
        dcm=self._energy_only_scan()
        activity['c_values']=not dcm
        if 'grating_line_density_l_mm' in self.variables:
            activity['grating_line_density_l_mm'] = bool(controls.get('pgm_available') and controls.get('grating_name'))
        if 'exit_slit_height_mm' in self.variables:
            activity['exit_slit_height_mm'] = bool(controls.get('exit_slit_name'))
        if 'exit_slit_element' in self.variables:
            names = controls.get('exit_slit_candidates') or []
            activity['exit_slit_element'] = bool(names and
                (len(names)>1 or self._raw_config().get('exit_slit_element') or controls.get('selection_error')))
        comparing=self.busy and self._worker_kind=='scan' and getattr(self,'_running_comparison',False)
        fixed = self.scan_engine.get()==_SCAN_INTERNAL or comparing
        ml_flanks = self.scan_engine.get()==_SCAN_INTERNAL and bool(document and _heat_ml_pair(document))
        for field in ('ml_bragg_wing_span_c','ml_bragg_wing_step_c'):
            activity[field] = ml_flanks
        self._sync_grid_detail()
        adaptive=bool(raw.get('adaptive_rays',False)) and not comparing
        show_budget=raw.get('mode')=='SURVEY' and not dcm
        if show_budget and not comparing:
            self._survey_section.grid()
        else:
            self._survey_section.grid_remove()
        native_controls = []
        for key in ('source_selection_max_queries','undulator_flux_range_decades','harmonic_overlap_points_per_side',
                    'startup_timeout_s','command_timeout_s','trace_timeout_s','export_timeout_s'):
            native_controls.extend(self._field_widgets.get(key, ()))
        for widget in native_controls:
            if fixed:
                widget.grid_remove()
            else:
                widget.grid()
        count_help = ('Initial weighted source samples per point. Adaptive increases the count until its target or a limit is reached. Compare uses the same fixed count for both tracers.'
                      if fixed else self._native_ray_count_help)
        for control in (self.labels['rays_per_point'],self.editors['rays_per_point']):
            control._workbench_tooltip.text=count_help
        self.setup_engine.configure(state='disabled' if self.busy else 'readonly')
        for name in ('adaptive_target_error_pct','adaptive_max_rays','adaptive_quality_scope',
                     'adaptive_min_rays','adaptive_max_passes','adaptive_max_point_time_s'):
            activity[name]=bool(activity.get(name,True)) and adaptive
        activity['adaptive_metric_tolerance_pct']=(adaptive and raw.get('adaptive_quality_scope')=='performance')
        for spec in PARAMETER_SCHEMA:
            key = spec['key']
            if key not in self.editors:
                continue
            enabled = bool(activity.get(key, True)) and not self.busy
            editor = self.editors[key]
            state = 'readonly' if (spec.get('choices') or key=='exit_slit_element') and enabled else 'normal' if enabled else 'disabled'
            editor.configure(state=state)
            if key in self.labels:self.labels[key].configure(foreground=self.INK if enabled else paint.DISABLED)
            if key in self.browse_buttons:
                self.browse_buttons[key].configure(state='normal' if enabled else 'disabled')
            if key in getattr(self,'rml_restore_buttons',{}):
                self.rml_restore_buttons[key].configure(state='normal' if enabled else 'disabled')
        if hasattr(self,'_beamline_optics'):
            blocked = self.busy or getattr(self,'_cooling_running',False)
            for key, (editor, reset) in self._beamline_optics.items():
                state = 'normal' if activity.get(key) and not blocked else 'disabled'
                editor.configure(state=state)
                reset.configure(state=state)
            self._beamline_slit_choice.configure(state='readonly'
                if activity.get('exit_slit_element') and not blocked else 'disabled')
            self._sync_beamline_library(update_selection=False)
        if 'rays_per_point' in self.labels:
            self.labels['rays_per_point'].configure(text=('Initial samples per point' if adaptive else 'Samples per point') if fixed else 'Initial rays per point' if adaptive else 'Rays per point')
        if hasattr(self,'_auto_worker_button'):
            self._auto_worker_button.configure(state='disabled' if self.busy else 'normal')
        self._update_worker_hint(raw)
        self._update_adaptive_pilot_hint(dict(raw,adaptive_rays=adaptive))
        for button in self.config_buttons:
            button.configure(state='disabled' if self.busy else 'normal')
        for entry in self.energy_grid_entries:
            entry.configure(state='disabled' if self.busy else 'normal')
        for control in self.scan_selectors:
            control.configure(state='disabled' if self.busy else 'readonly')
        thermal_hash = document['rml_sha256'] if document else None
        if self.thermal_input_hash != thermal_hash:
            self.thermal_selection.clear()
            self.thermal_input_hash = thermal_hash
            self._refresh_optic_geometry_warnings()
        thermal_available = bool(document and _cooling_optics(heatload_elements(document)) and
                                 not self.busy and
                                 not getattr(self,'_cooling_running',False))
        geometry_state = 'disabled' if self.busy or self._cooling_running else 'normal'
        for notice in (self._thermal_geometry_warning,self._cooling_geometry_warning):
            for button in notice.buttons:
                button.configure(state=geometry_state)
        self.thermal_elements_button.configure(state='normal' if thermal_available else 'disabled')
        for editor in (self._thermal_energy_entry,self._thermal_temperature,self._thermal_conductivity):
            editor.configure(state='normal' if thermal_available else 'disabled')
        for editor in (self.thermal_sampling,self._thermal_optics):
            editor.configure(state='readonly' if thermal_available else 'disabled')
        thermal_bragg=bool(document and _heat_ml_pair(document))
        if thermal_bragg and self.scan_engine.get()==_SCAN_INTERNAL:
            if not self.bragg_curve_button.winfo_manager():
                self.bragg_curve_button.pack(side='left',fill='x',expand=True,padx=(0,4))
            self.bragg_curve_button.configure(state='disabled' if self.busy else 'normal')
        else:
            self.bragg_curve_button.pack_forget()
        self._sync_energy_scan_inputs()
        self._thermal_c_entry.configure(state='normal' if thermal_available and
            controls.get('pgm_available') and not thermal_bragg else 'disabled')
        self._thermal_slit_entry.configure(state='normal' if thermal_available and
                                           controls.get('exit_slit_name') else 'disabled')
        self.thermal_compare_button.configure(state='normal' if thermal_available and
                                              self.thermal_selection else 'disabled')
        self._update_heat_view_hint()
        sweep_available = (thermal_available and (controls.get('pgm_available') or thermal_bragg) and _transient_optics(document)
                           and 'undulator' in document['source']['type'].lower())
        for button in self._thermal_sweep_buttons.values():
            button.configure(state='normal' if sweep_available else 'disabled')
        self._thermal_stop.configure(state='normal' if self.busy and self._running_thermal and
                                     not self.cancel_requested else 'disabled')
        self._thermal_open.configure(state='disabled' if self.busy else 'normal')
        self._thermal_export_figure.configure(state='normal' if self._thermal_result is not None else 'disabled')
        self._thermal_export_csv.configure(state='normal' if self._thermal_result is not None else 'disabled')
        self._thermal_plot_selector.configure(state='readonly' if self._thermal_result is not None else 'disabled')
        for energy,cbox,buttons in self.point_controls:
            available = document is not None and not self.busy
            energy.configure(state='normal' if available else 'disabled')
            cbox.configure(state='normal' if available and not dcm else 'disabled')
            for button in buttons:
                button.configure(state='normal' if available else 'disabled')
        try:
            choices=_as_sequence(raw.get('c_values',[]),float)
        except (TypeError,ValueError):
            choices=[]
        for _,cbox,_ in self.point_controls:
            cbox.configure(values=[f'{c:.12g}' for c in choices])
        self._thermal_c_entry.configure(values=[f'{c:.12g}' for c in choices])
        for run,stop,opened,export in self.scan_buttons:
            run.configure(state='disabled' if self.busy or document is None else 'normal')
            stop.configure(state='normal' if self.busy and self._worker_kind=='scan' and
                           not self._running_thermal and not self.cancel_requested else 'disabled')
            opened.configure(state='disabled' if self.busy else 'normal')
        self._sync_plot_exports()
        for button in getattr(self,'scan_cache_buttons',[]):
            button.configure(state='disabled' if self.busy else 'normal')
        for _run, stop, _opened, _export in self.scan_buttons:
            if self.busy and self._worker_kind == 'scan':
                if not stop.winfo_manager():
                    stop.pack(fill='x',pady=(3,0))
            else:
                stop.pack_forget()
        self._sync_stage_visibility()
        self._sync_sideview_trace_controls()
        self._sync_source_controls()
        self._sync_heatload_controls()
        self._sync_mono_design()
        if hasattr(self,'mode_hint'):
            mode = raw.get('mode','PRECISION')
            count = raw.get('rays_per_point','—')
            try:
                count = f'{int(count):,}'
            except (TypeError, ValueError, OverflowError):
                pass
            note = 'exact support traces; other map cells may be interpolated' if mode=='SURVEY' else 'every available grid point is raytraced'
            rays_note=f'{count} initial rays per point; adaptive statistics' if adaptive else f'{count} rays per point'
            self.mode_hint.set(f'Active: {mode} · {rays_note}. {note}.')
        if fixed:
            self.mode_hint.set(f"{'Compare' if comparing else 'Internal'} · {raw['optics_mode']} optics · {raw['rays_per_point']} {'initial ' if adaptive else ''}samples per point")
            self.work_hint.set('Compare runs both tracers at one point.' if comparing else 'SURVEY spends its fixed new-trace budget adaptively, including E/c midpoints; cache hits are free.' if raw.get('mode')=='SURVEY' and not dcm else 'Each reachable point is traced directly.')
        else:
            self._update_work_estimate(raw)
        if getattr(self,'_ai_queue',None) is not None:self._sync_ai_activity()

    def _update_work_estimate(self, config=None):
        if not hasattr(self,'work_hint'):
            return
        estimator = globals().get('estimate_scan_work')
        if estimator is None:
            self.work_hint.set('Work depends on traced points × rays per point; fast mode still traces the full geometry.')
            return
        try:
            work = estimator(config if config is not None else self._raw_config(),
                             rml_info=self._scan_rml_document())
            rays = int(work['rays_per_trace'])
            traces = int(work['upper_trace_count'])
            total = int(work.get('total_ray_upper_bound',traces*rays))
            if total >= 1_000_000_000:
                workload = f'{total/1_000_000_000:.3g}B'
            elif total >= 1_000_000:
                workload = f'{total/1_000_000:.3g}M'
            else:
                workload = f'{total:,}'
            message = f'Work before cache: up to {traces:,} traces × {rays:,} rays ({workload} rays).'
            raw=config if config is not None else self._raw_config()
            try:
                energy_start=float(raw['energy_min_ev'])
                energy_stop=float(raw['energy_max_ev'])
                energy_step=float(raw['energy_step_ev'])
                grid_count=int(math.floor((energy_stop-energy_start)/energy_step+1e-12))+1
                grid_end=energy_start+(grid_count-1)*energy_step
                focus_count=('no c axis' if work.get('focus_points')==1 and
                             (work.get('source_type','').lower().find('dcm')>=0 or
                              (self._scan_rml_document() or {}).get('summary',{}).get('monochromator_type')=='DCM')
                             else f'{int(work["focus_points"]):,} c values')
                message=(f'E start {energy_start:g} eV · E end {grid_end:g} eV '
                         f'(limit {energy_stop:g} eV) · ΔE {energy_step:g} eV · {focus_count}. '
                         + message)
            except (KeyError,TypeError,ValueError,OverflowError,AttributeError):
                pass
            if raw.get('adaptive_rays'):
                maximum=int(raw.get('adaptive_max_rays',DEFAULT_CONFIG.get('adaptive_max_rays',5000000)))
                passes=int(raw.get('adaptive_max_passes',DEFAULT_CONFIG.get('adaptive_max_passes',3)))
                message=(f'Before cache: up to {traces:,} exact points; adaptive starts at {rays:,} rays, '
                         f'up to {maximum:,} per pass / {passes} passes per point.')
            if work.get('source_only_flux_queries'):
                query_limit=int(raw.get('source_selection_max_queries',DEFAULT_CONFIG.get('source_selection_max_queries',20000)))
                message += (f' On-axis LW central-cone flux selects the harmonic at each energy. '
                            f'The limit is {query_limit:,} source evaluations including cached pairs.')
            if work.get('method')=='SURVEY':
                reference = work.get('reference_energy_traces')
                extra = work.get('additional_starting_traces')
                if work.get('source_only_flux_queries') and extra is not None:
                    anchors=int(work.get('sparse_anchor_estimate',0))
                    initial=int(work.get('initial_trace_estimate',anchors+int(extra)))
                    message += (f' Initial optical support: about {initial:,} points '
                                f'({anchors:,} edge anchors + {int(extra):,} additional); '
                                'source flux is queried separately.')
                    if hasattr(self,'survey_start_hint'):
                        compact=int(DEFAULT_CONFIG.get('survey_initial_ray_points',24))
                        advice=f' {compact:,} additional points is a compact starting choice.' if int(extra)>compact else ''
                        self.survey_start_hint.set(
                            f'Estimated startup: about {initial:,} optical points. Larger additional counts '
                            f'increase startup work.{advice} Source-flux queries do not raytrace the beamline.')
                elif reference is not None and extra is not None:
                    message += f' Initial support: about {int(reference):,} reference energies + {int(extra):,} extra traces.'
                    if hasattr(self,'survey_start_hint'):
                        self.survey_start_hint.set(
                            f'This source may need {int(reference):,} per-energy optical anchors, plus '
                            f'{int(extra):,} additional traces. More starting traces increase startup work.')
            self.work_hint.set(message)
        except (ValueError,TypeError,KeyError,OverflowError):
            self.work_hint.set('Enter valid scan values to estimate the amount of work.')
            if hasattr(self,'survey_start_hint'):
                self.survey_start_hint.set('Enter valid scan values to estimate the initial optical support.')

    def _persist_settings(self, config=None):
        pending = self._settings_job
        self._settings_job = None
        if pending:
            try:
                self.root.after_cancel(pending)
            except tk.TclError:
                pass
        try:
            config = validate_config(config if config is not None else self._raw_config(),require_files=False)
            summary = (self._scan_rml_document() or {}).get('summary',{})
            if summary.get('original_path') and config['rml_path'] == summary['path']:
                config['rml_path'] = summary['original_path']
            # Keep the DCM preset out of global preferences across restarts.
            if previous := getattr(self, '_pre_dcm_sampling', None):
                config = validate_config({**config, **previous}, require_files=False)
            save_config(self._settings_file,config)
        except (ValueError,TypeError):
            # A partly typed number must not overwrite the last valid settings.
            return False
        except OSError as exc:
            if hasattr(self,'log'):
                self._append_log(f'Could not save preferences automatically: {exc}')
            return False
        return True

    def _picker_directory(self, key):
        value = self.variables[key].get().strip()
        candidate = Path(value).expanduser() if value else Path.home()
        return str(candidate if candidate.is_dir() else candidate.parent)

    def _browse(self, key):
        current = self.variables[key].get().strip()
        initialdir = self._picker_directory(key)
        if key.endswith('_dir') or key.endswith('_directory'):
            path = ask_directory(parent=self.root,title='Select a folder',initialdir=current or initialdir)
        else:
            filters = ([('RAY Beamline','*.rml *.xml'),('All files','*')] if key=='rml_path' else
                [('rayui-background','*.exe'),('All files','*')] if os.name=='nt' else
                [('RAY-UI launcher','rayui.sh rayui-background rayui'),('Shell scripts','*.sh'),('All files','*')])
            path = ask_open_file(parent=self.root,title='Select a beamline RML' if key=='rml_path' else 'Select a file',
                                 initialdir=initialdir,filetypes=filters)
        if path:
            if key=='rml_path':
                self._activate_beamline_rml(path, show_error=True)
            else:
                self.variables[key].set(path)
            self._persist_settings()

    def _resolve_rml_selection(self):
        current = self.variables['rml_path'].get().strip()
        if not current:
            self._browse('rml_path')
            return self._scan_rml_document() is not None
        candidate = Path(current).expanduser()
        if not candidate.is_dir():
            if self._scan_rml_document() is None:
                self._load_rml(show_error=True)
            return self._scan_rml_document() is not None
        matches = sorted(path for path in candidate.iterdir() if path.is_file() and path.suffix.lower()=='.rml')
        if len(matches)==1:
            chosen = str(matches[0])
        else:
            chosen = ask_open_file(parent=self.root,title='Select a beamline RML',
                initialdir=str(candidate),filetypes=[('RAY Beamline','*.rml'),('XML','*.xml'),('All files','*')])
        if not chosen:
            return False
        self._activate_beamline_rml(chosen, show_error=True)
        return self._scan_rml_document() is not None

    def load_settings(self):
        if self.busy:
            return
        path = ask_open_file(parent=self.root, title='Load scan settings', filetypes=[('JSON','*.json')])
        if not path:
            return
        try:
            self._set_config(load_config(path))
            self._sync_activity()
            self._load_rml(show_error=False)
            self.dirty_caption.set('Settings loaded · start the scan in Performance.')
            self._persist_settings()
        except Exception as exc:
            messagebox.showerror('Scan settings', str(exc), parent=self.root)

    def save_settings(self):
        try:
            self._apply_pending_c_range()
            config = validate_config(self._raw_config(), require_files=False)
            path = ask_save_file(parent=self.root, title='Save scan settings',
                                                defaultextension='.json', filetypes=[('JSON','*.json')])
            if path:
                save_config(path, config)
                self.status.set('Scan settings saved')
        except Exception as exc:
            messagebox.showerror('Scan settings', str(exc), parent=self.root)

    def reset_settings(self):
        if self.busy:
            return
        self._set_config(DEFAULT_CONFIG)
        self._sync_activity()
        self._load_rml(show_error=False)
        self.dirty_caption.set('Default settings restored.')
        self._persist_settings()

    def _build_sideview_tab(self):
        controls=ttk.Frame(self.tabs['sideview'],style='Card.TFrame',padding=(10,5,10,2))
        controls.pack(fill='x')
        self._sideview_controls=controls
        self._sideview_control_groups={}
        self._sideview_control_layout=None

        def selector(key,label,variable,values,width,help_text=None):
            group=ttk.Frame(controls,style='Card.TFrame')
            title=ttk.Frame(group,style='Card.TFrame');title.pack(fill='x')
            caption=ttk.Label(title,text=label,style='Card.TLabel')
            caption.pack(side='left')
            editor=ttk.Combobox(group,textvariable=variable,values=values,state='readonly',
                width=width,style='Compact.TCombobox')
            editor.pack(fill='x',pady=(2,0))
            editor.bind('<<ComboboxSelected>>',lambda _event:self._sideview_changed())
            _parameter_help(editor,help_text,caption)
            self._sideview_control_groups[key]=group
            return editor

        self.sideview_source_editor=selector('source','Geometry source',self.sideview_source,
            self.SIDEVIEW_SOURCES,20,
            'Current input RML uses the file selected in Files and its exit-slit override. '
            'Displayed result RML uses the original geometry stored in that result and its recorded slit setting. '
            'For Gaussian sources, the reference geometry can show a magnified paraxial guide. '
            'For dipoles, it shows the source fan at the RML photon energy up to the first element. '
            'These widths are schematic. Longitudinal and transverse scales are '
            'independent; unsupported or inconsistent data are identified in Geometry notes.')
        self.sideview_beam_editor=selector('display','Beam display',self.sideview_beam_mode,
            self.SIDEVIEW_DISPLAYS,13,'Choose metric RML geometry, a calculated beam snapshot, or a simplified presentation schematic. '
            'Trace beam runs the selected tracer and switches this view to Traced rays.')
        self.sideview_scope_editor=selector('view','View',self.sideview_scope,list(self.SIDEVIEW_SCOPES),17,'Select the portion of the beamline to display. Reuses the current geometry or trace.')

        actions=ttk.Frame(controls,style='Card.TFrame')
        self._sideview_control_groups['actions']=actions
        fit=ttk.Button(actions,text='Fit view',command=self._sideview_changed,style='Compact.TButton')
        open_trace=ttk.Button(actions,text='Open trace…',command=self._open_sideview_trace)
        self.config_buttons.append(open_trace)
        self.sideview_notes_button=ttk.Button(actions,text='Geometry notes…',
            command=self._show_sideview_notes,state='disabled',style='Compact.TButton')
        export=ttk.Button(actions,text='Export figure…',command=lambda:self.export_figure('sideview'),
            style='Compact.TButton')
        clear_cache = self._result_cache_button(actions, 'sideview')
        self._sideview_action_buttons=(fit,open_trace,self.sideview_notes_button,export,clear_cache)

        trace=ttk.Frame(controls,style='Card.TFrame')
        self._sideview_control_groups['trace']=trace
        trace.columnconfigure(0,weight=1)
        fields=ttk.Frame(trace,style='Card.TFrame');fields.grid(row=0,column=0,sticky='w')
        self._sideview_trace_fields=fields
        self._sideview_trace_editors=[]
        options_host = ttk.Frame(fields, style='Card.TFrame')
        options_host.grid(row=0, column=2, sticky='sew', padx=4)
        options = self._parameter_panel(options_host, 'Trace settings', 'rays')
        for index,(label,variable,width) in enumerate((
                ('Energy [eV]',self.sideview_trace_energy,9),
                ('c',self.sideview_trace_c,7),
                ('Diagnostic rays',self.sideview_trace_rays,11))):
            cell = ttk.Frame(fields if index<2 else options, style='Card.TFrame')
            cell.grid(row=0, column=index if index<2 else 0, sticky='ew', padx=(0,9))
            caption=ttk.Label(cell,text=label,style='Card.TLabel')
            caption.pack(anchor='w')
            entry=ttk.Entry(cell,textvariable=variable,width=width,style='Compact.TEntry')
            entry.pack(fill='x',pady=(2,0))
            _parameter_help(entry,{'Energy [eV]':'Photon energy for the next diagnostic trace.',
                                   'c':'PGM focusing factor for the next diagnostic trace.',
                                   'Diagnostic rays':'Number of source rays launched for the next SideView trace.'}[label],caption)
            if label=='c':self.sideview_trace_c_editor=entry
            entry.bind('<KeyRelease>',lambda _event:setattr(self,'_sideview_trace_inputs_touched',True))
            self._sideview_trace_editors.append(entry)
        cell=ttk.Frame(options,style='Card.TFrame');cell.grid(row=1,column=0,sticky='ew',pady=(6,0))
        caption=ttk.Label(cell,text='Tracer',style='Card.TLabel')
        caption.pack(anchor='w')
        self.sideview_tracer_editor=ttk.Combobox(cell,textvariable=self.sideview_tracer,
            values=tuple(self.SIDEVIEW_TRACERS),state='readonly',width=9,style='Compact.TCombobox')
        self.sideview_tracer_editor.pack(fill='x',pady=(2,0))
        self.sideview_tracer_editor.bind('<<ComboboxSelected>>', self._select_sideview_tracer)
        _parameter_help(self.sideview_tracer_editor,'Internal uses the detailed source in a 0.1% band and the Workbench optics. '
            'RayUI uses its own source and RML optics and needs the RayUI background executable.',caption)
        cell=ttk.Frame(options,style='Card.TFrame');cell.grid(row=2,column=0,sticky='ew',pady=(6,0))
        caption=ttk.Label(cell,text='Optical reflectivity',style='Card.TLabel')
        caption.pack(anchor='w')
        self.sideview_optics_editor=ttk.Combobox(cell,textvariable=self.sideview_optics_mode,
            values=('fast','accurate'),state='readonly',width=11,style='Compact.TCombobox')
        self.sideview_optics_editor.pack(fill='x',pady=(2,0))
        self.sideview_optics_editor.bind('<<ComboboxSelected>>',lambda _event:self._sideview_trace_input_changed())
        _parameter_help(self.sideview_optics_editor,'Independent of Scan: fast uses ideal mirror/grating reflection; '
            'accurate uses the RML coatings. Both modes include the selected tracer’s crystal and foil response. '
            'Applies to the next Trace beam snapshot; RML geometry outlines do not depend on reflectivity.',caption)
        options.columnconfigure(0, weight=1)
        self._sideview_trace_actions=ttk.Frame(trace,style='Card.TFrame')
        self.sideview_trace_button=ttk.Button(self._sideview_trace_actions,text='Trace beam',
            command=self._start_sideview_trace,style='Run.TButton')
        self.sideview_trace_button.pack(side='left')
        self.sideview_trace_cancel_button=ttk.Button(self._sideview_trace_actions,text='Stop',
            command=self.cancel_calculation,state='disabled',style='Stop.TButton')
        self.sideview_trace_cancel_button.pack(side='left',padx=(5,0))
        _WorkbenchTooltip(self.sideview_trace_button,'Run the selected tracer with the current input RML, energy, c, '
            'ray count, reflectivity and PGM overrides. The resulting snapshot shows weighted RMS widths and divergence. '
            'Hover over a drift for its statistics.')
        controls.bind('<Configure>',self._layout_sideview_controls,add='+')
        self._layout_sideview_controls()

        plot_options = ttk.Frame(self.tabs['sideview'], style='Card.TFrame')
        plot_options.pack(fill='x')
        self._sideview_width_toggle = ttk.Checkbutton(plot_options, text='Magnify beam widths',
            variable=self.sideview_magnify_widths, command=self._sideview_changed)
        _WorkbenchTooltip(self._sideview_width_toggle,
            'Enlarge only the drawn beam widths for a whole-line overview. Aperture detail always uses physical widths.')
        self._sideview_tails_toggle = ttk.Checkbutton(plot_options, text='Show faint tails',
            variable=self.sideview_show_faint_tails, command=self._sideview_changed)
        _WorkbenchTooltip(self._sideview_tails_toggle,
            'Show positive intensities below the common colour scale in its lowest colour. Ray data and flux are unchanged.')
        status=self._sideview_status_label=ttk.Label(plot_options,textvariable=self.sideview_trace_status,style='Muted.TLabel',
            padding=(11,0,11,2),wraplength=800,justify='left')
        status.pack(side='left',fill='x',expand=True)
        status.bind('<Configure>',lambda event:status.configure(wraplength=max(160,event.width-22)))
        caption=ttk.Label(self.tabs['sideview'],textvariable=self.sideview_caption,style='Muted.TLabel',
            wraplength=800,padding=(11,0,11,3),justify='left')
        caption.pack(fill='x')
        caption.bind('<Configure>',lambda event:caption.configure(wraplength=max(160,event.width-22)))
        self.plot_panels['sideview']=_WorkbenchPlotPanel(self.tabs['sideview'])
        self.plot_panels['sideview'].placeholder.configure(text=
            'Choose a beamline in Files to inspect its side and top views.\n'
            'A completed performance scan is not required.')
        self.plot_panels['sideview'].frame.bind('<Configure>',self._sideview_resized,add='+')

    def _layout_sideview_controls(self,event=None):
        controls=getattr(self,'_sideview_controls',None)
        if controls is None:return
        width=int(event.width) if event is not None else max(760,controls.winfo_width())
        # Derive breakpoints from real Tk font/DPI requests as well as the
        # compact defaults; fixed pixel thresholds can clip on high-DPI Windows.
        button_widths=[button.winfo_reqwidth() for button in self._sideview_action_buttons]
        header_width=sum(self._sideview_control_groups[key].winfo_reqwidth()
                         for key in ('source','display','view'))+14
        action_pair_width=max(button_widths[::2])+max(button_widths[1::2])+6
        trace_width=self._sideview_trace_fields.winfo_reqwidth()+self._sideview_trace_actions.winfo_reqwidth()+20
        wide_minimum=max(header_width+action_pair_width+27,trace_width)
        medium_minimum=max(header_width+20,sum(button_widths)+32,trace_width)
        layout=_workbench_sideview_control_layout(width,wide_minimum,medium_minimum)
        if layout==getattr(self,'_sideview_control_layout',None):return
        self._sideview_control_layout=layout
        for index in range(4):
            controls.columnconfigure(index,weight=1 if index<layout['columns'] else 0)
        for key,group in self._sideview_control_groups.items():
            row,column,span=layout[key]
            group.grid(row=row,column=column,columnspan=span,sticky='ew',
                padx=(0,7 if column+span<layout['columns'] else 0),pady=(0,4))
        columns=layout['action_columns']
        for index,button in enumerate(self._sideview_action_buttons):
            button.grid(row=index//columns,column=index%columns,sticky='ew',padx=(0,3),pady=(0,2))
        actions=self._sideview_control_groups['actions']
        for index in range(4):actions.columnconfigure(index,weight=1 if index<columns else 0)
        self._sideview_trace_actions.grid(
            row=0 if layout['trace_actions_inline'] else 1,
            column=1 if layout['trace_actions_inline'] else 0,
            sticky='se' if layout['trace_actions_inline'] else 'w',
            pady=(0,0) if layout['trace_actions_inline'] else (4,0))
        self._sync_sideview_trace_row()

    def _sync_sideview_trace_row(self):
        tracing=self.busy and self._worker_kind=='sideview'
        schematic=self.sideview_beam_mode.get()=='Schematic' and not tracing
        row=self._sideview_control_groups.get('trace')
        if row is not None:
            row.grid_remove() if schematic else row.grid()
        label=getattr(self,'_sideview_status_label',None)
        if label is not None:
            label.configure(textvariable=self.sideview_schematic_hint if schematic else self.sideview_trace_status)

    def _sideview_resized(self,event):
        # Rebuild at the actual canvas size: the component ledger, wrapped
        # notes and numerical scale amplification must follow pane resizing.
        size=(int(event.width),int(event.height))
        if min(size)<100 or size==getattr(self,'_sideview_panel_size',None):
            return
        self._sideview_panel_size=size
        self._invalidate_sideview()

    def _sideview_figure(self):
        panel=self.plot_panels['sideview']
        frame=getattr(panel,'frame',None)
        width,height=1080,780
        if frame is not None:
            w,h=frame.winfo_width(),frame.winfo_height()
            if w>100 and h>100:
                toolbar=getattr(panel,'toolbar',None)
                bar=toolbar.winfo_height() if toolbar is not None else 32
                width,height=w,max(280,h-max(30,bar))
        figure=Figure(figsize=(width/100.,height/100.),dpi=100)
        figure._beamline_compact_requested=True
        return figure

    def _sideview_changed(self):
        self._sync_sideview_trace_controls()
        if isinstance(getattr(self,'dirty',None),dict):
            self.dirty['sideview'] = True
        self._render_current()

    def _sync_sideview_trace_controls(self):
        busy=bool(getattr(self,'busy',False))
        traced=getattr(self,'sideview_beam_mode',None)
        traced=traced is not None and traced.get()=='Traced rays'
        source=getattr(self,'sideview_source_editor',None)
        if source is not None:source.configure(state='disabled' if traced else 'readonly')
        for editor in getattr(self,'_sideview_trace_editors',[]):
            editor.configure(state='disabled' if busy else 'normal')
        c_editor=getattr(self,'sideview_trace_c_editor',None)
        if c_editor is not None and not self._sideview_uses_c():
            c_editor.configure(state='disabled')
        mode_editor=getattr(self,'sideview_optics_editor',None)
        if mode_editor is not None:mode_editor.configure(state='disabled' if busy else 'readonly')
        tracer_editor=getattr(self,'sideview_tracer_editor',None)
        if tracer_editor is not None:tracer_editor.configure(state='disabled' if busy else 'readonly')
        button=getattr(self,'sideview_trace_button',None)
        if button is not None:button.configure(state='disabled' if busy else 'normal')
        stop=getattr(self,'sideview_trace_cancel_button',None)
        if stop is not None:stop.configure(state='normal' if busy and
            getattr(self,'_worker_kind','scan')=='sideview' and not getattr(self,'cancel_requested',False) else 'disabled')
        if hasattr(self,'_sideview_control_groups'):self._sync_sideview_trace_row()

    def _invalidate_sideview(self):
        # Debounce partial numeric input; never draw geometry on the scan worker.
        if not isinstance(getattr(self,'dirty',None),dict):
            return
        self.dirty['sideview'] = True
        self._sideview_notes = []
        button = getattr(self,'sideview_notes_button',None)
        if button is not None:
            button.configure(state='disabled')
        if not hasattr(self,'right_tabs') or self.right_tabs.select()!=str(self.tabs.get('sideview')):
            return
        pending = getattr(self,'_sideview_job',None)
        if pending:
            self.root.after_cancel(pending)
        self._sideview_job = self.root.after(160,self._sideview_redraw)

    def _sideview_redraw(self):
        self._sideview_job = None
        self._render_current()

    def _sideview_data(self):
        source = self.sideview_source.get()
        if source == 'Displayed result RML':
            metadata = (getattr(self,'result',None) or {}).get('metadata',{})
            document = metadata.get('beamline')
            if not isinstance(document,dict):
                raise ValueError('Open a result containing RML data, or choose Current input RML.')
            controls = metadata.get('effective_controls')
            if not isinstance(controls,dict):
                controls = resolve_pgm_controls(document,DEFAULT_CONFIG)
        else:
            document = self._scan_rml_document()
            if not isinstance(document,dict):
                raise ValueError('Choose a valid beamline RML file in Files.')
            raw = self._raw_config()
            # Unrelated partly edited scan inputs must not hide valid geometry.
            geometry_config = {key:raw.get(key) for key in
                (*self.RML_CONTROL_FIELDS,'exit_slit_element')}
            geometry_config = validate_config(geometry_config,require_files=False)
            controls = resolve_pgm_controls(document,geometry_config)
        return document,controls,source

    def _show_sideview_notes(self):
        notes = list(getattr(self,'_sideview_notes',[]) or [])
        if not notes:
            return
        text = '\n\n'.join(f'{index}. {note}' for index,note in enumerate(notes,start=1))
        if len(notes)<=4 and len(text)<1400:
            messagebox.showinfo('Geometry notes',text,parent=self.root)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title('Geometry notes')
        dialog.transient(self.root)
        _size_reading_window(dialog, self.root, 760, 440)
        dialog.minsize(420,240)
        outer = ttk.Frame(dialog,padding=12)
        outer.pack(fill='both',expand=True)
        ttk.Label(outer,text='Geometry and beam details',style='Section.TLabel').pack(fill='x',pady=(0,10))
        body = ttk.Frame(outer)
        body.pack(fill='both',expand=True)
        viewer = tk.Text(body,wrap='word',background=paint.PANEL,foreground=self.INK,
                         relief='flat',padx=10,pady=10,font=(self.font,10))
        scroll = ttk.Scrollbar(body,orient='vertical',command=viewer.yview)
        viewer.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        viewer.pack(fill='both',expand=True)
        viewer.insert('1.0',text)
        viewer.configure(state='disabled')
        ttk.Button(outer,text='Close',command=dialog.destroy).pack(anchor='e',pady=(10,0))
        def dismiss(_event=None):
            dialog.destroy()
            return 'break'
        dialog.bind('<Escape>',dismiss)

    def _sideview_uses_c(self):
        controls=getattr(self,'_pgm_controls',{})
        document=getattr(self,'_input_rml_document',None)
        if self.sideview_tracer.get()=='Internal':
            return bool(controls.get('pgm_available') or (document and _heat_ml_pair(document)))
        return bool(controls.get('grating_name'))

    def _sideview_trace_request_values(self):
        uses_c=self._sideview_uses_c()
        try:
            energy=float(self.sideview_trace_energy.get())
            c_factor=float(self.sideview_trace_c.get()) if uses_c else None
            rays=float(self.sideview_trace_rays.get())
        except (TypeError,ValueError,OverflowError):
            raise ValueError('Enter a positive energy and a whole number of rays. For a PGM, enter c > 1.') from None
        if not (math.isfinite(energy) and energy>0 and (not uses_c or (math.isfinite(c_factor) and c_factor>1.))
                and math.isfinite(rays) and rays>=2 and rays.is_integer()):
            raise ValueError('Enter a positive energy and at least 2 whole rays. For a PGM, enter c > 1.')
        return energy,c_factor,int(rays)

    def _sideview_trace_input_changed(self):
        if not getattr(self,'_sideview_trace_prefilling',False):
            self._sideview_trace_inputs_touched=True
            self._mark_sideview_changed()

    def _mark_sideview_changed(self, *_):
        if getattr(self, '_sideview_trace_data', None):
            self.sideview_trace_status.set('Inputs changed · previous snapshot shown. Select Trace beam to update.')

    def _prefill_sideview_trace_inputs(self,layout):
        if getattr(self,'_sideview_trace_inputs_touched',False):return
        reference=layout.get('reference') or {}
        self._sideview_trace_prefilling=True
        try:
            for key,variable in (('energy_ev',getattr(self,'sideview_trace_energy',None)),
                                 ('cff',getattr(self,'sideview_trace_c',None))):
                value=_workbench_finite(reference.get(key))
                if variable is not None and math.isfinite(value) and value>0:variable.set(f'{value:g}')
        finally:self._sideview_trace_prefilling=False

    @staticmethod
    def _sideview_worker_options():
        kwargs={'stdout':subprocess.PIPE,'stderr':subprocess.STDOUT,'text':True,
                'encoding':'utf-8','errors':'replace','bufsize':1}
        if os.name=='nt':
            kwargs['creationflags']=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
        else:kwargs['start_new_session']=True
        return kwargs

    def _select_sideview_tracer(self, event):
        self._sideview_tracer_explicit = True
        self._sync_sideview_trace_controls()
        if not self.busy:
            if self.sideview_tracer.get() == 'Internal':
                self._close_sideview_session()
            else:
                self._prepare_sideview()

    def _prepare_sideview(self):
        import tempfile
        if self.busy or self.closing:
            return
        if not getattr(self, '_sideview_tracer_explicit', False):
            try:
                launcher = resolve_rayui_executable(self.variables['ray_executable'].get())
                available = launcher.is_file() and (os.name == 'nt' or os.access(launcher, os.X_OK))
            except (OSError, ValueError):
                available = False
            document = getattr(self, 'rml_document', None) or {}
            wave = is_wave_source(document.get('source', {}).get('type', ''))
            default = 'RayUI' if available or wave else 'Internal'
            if self.sideview_tracer.get() != default:
                self.sideview_tracer.set(default)
                self._sync_sideview_trace_controls()
            if not available:
                return
        if self.sideview_tracer.get() != 'RayUI' or 'sideview' in self._fresh_results:
            return
        process = getattr(self, '_sideview_session', None)
        if process is not None and process.poll() is None:
            return
        self._close_sideview_session()
        try:
            energy, cff, rays = self._sideview_trace_request_values()
            config = dict(self.transfer_point(self._raw_config(), energy),
                          optics_mode=self.sideview_optics_mode.get())
            if not config.get('rml_path'):
                return
            request = dict(config=config, energy_eV=energy, c_factor=cff, number_rays=rays)
            self._sideview_warm_dir = tempfile.TemporaryDirectory(prefix='sideview-start-')
            path = Path(self._sideview_warm_dir.name) / 'prepare.json'
            path.write_text(json.dumps(request), encoding='utf-8')
            self._sideview_process(path, None, True, self._sideview_worker_options())
            self._sideview_idle = self.root.after(120000, self._close_sideview_session)
        except (OSError, TypeError, ValueError) as exc:
            self._close_sideview_session()
            self._event_log(f'Side view preparation skipped: {exc}')

    def _close_sideview_session(self):
        idle = getattr(self, '_sideview_idle', None)
        if idle is not None:
            self.root.after_cancel(idle)
            self._sideview_idle = None
        folder = getattr(self, '_sideview_warm_dir', None)
        self._sideview_warm_dir = None
        process = getattr(self, '_sideview_session', None)
        self._sideview_session = None
        if process is not None:
            # EOF tells the idle worker to quit its own RAY process first.
            try:
                process.stdin.close()
            except OSError:
                pass
            def reap():
                process.wait()
                if folder is not None:
                    folder.cleanup()
            threading.Thread(target=reap, daemon=True).start()
        elif folder is not None:
            folder.cleanup()

    def _sideview_process(self, request_path, output, persistent, kwargs):
        idle = getattr(self, '_sideview_idle', None)
        if idle is not None:
            self.root.after_cancel(idle)
            self._sideview_idle = None
        if not persistent:
            self._close_sideview_session()
            return subprocess.Popen(workbench_command(WORKBENCH_ENTRY, '--sideview-trace',
                                    str(request_path), str(output)), env=worker_environment(), **kwargs)
        process = getattr(self, '_sideview_session', None)
        if process is None or process.poll() is not None:
            if process is not None:
                self._close_sideview_session()
            process = subprocess.Popen(workbench_command(WORKBENCH_ENTRY, '--sideview-session'),
                                       stdin=subprocess.PIPE, env=worker_environment(), **kwargs)
            self._sideview_session = process
        try:
            process.stdin.write(json.dumps([str(request_path), str(output) if output is not None else None]) + '\n')
            process.stdin.flush()
        except OSError:
            self._close_sideview_session()
            raise
        return process

    def _start_sideview_trace(self):
        if self.busy:
            return
        try:
            if not self._resolve_rml_selection():return
            energy,c_factor,number_rays=self._sideview_trace_request_values()
            tracer=self.sideview_tracer.get()
            engine=self.SIDEVIEW_TRACERS[tracer]
            config=_diagnostic_trace_config(dict(self.transfer_point(self._raw_config(),energy),optics_mode=self.sideview_optics_mode.get()),
                                            number_rays,engine=engine)
            directory=Path(config['output_dir']).expanduser().resolve()/(
                'sideview_'+_gui_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            directory.mkdir(parents=True,exist_ok=False)
            output=directory/'traced_beam.json'
            cancel_file=directory/'cancel.requested'
            request={'config':config,'engine':engine,'energy_eV':energy,'c_factor':c_factor,
                     'number_rays':number_rays,'cancel_file':str(cancel_file),
                     'fresh_calculation':'sideview' in self._fresh_results}
            request_path=directory/'request.json'
            request_path.write_text(json.dumps(request,indent=2,ensure_ascii=False),encoding='utf-8')
            kwargs = self._sideview_worker_options()
            persistent = engine == 'rayui' and not request['fresh_calculation']
            process = self._sideview_process(request_path, output, persistent, kwargs)
            self.process=process
            self._worker_kind='sideview'
            self._sideview_trace_output=output
            self._sideview_trace_finished=False
            self.cancel_file=cancel_file
            self.busy=True
            self._fresh_run_started('sideview')
            self.cancel_requested=False
            self._cancel_at=None
            self.started=time.monotonic()
            self._stage_started=self._last_activity=self.started
            self._stage_name=f'Side view · {tracer}'
            self._reset_stage_eta()
            self._monitor.set_worker_pid(process.pid,ray_executable=config['ray_executable'] if engine=='rayui' else None)
            c_caption='' if c_factor is None else f' · c={c_factor:g}'
            self.sideview_trace_status.set(f'{tracer} · tracing {number_rays:,} rays · {energy:g} eV{c_caption} · {config["optics_mode"]}')
            self.status.set('Tracing the SideView beam…')
            self.remaining.set('Remaining  —')
            self.progress['value']=0
            self._event_log(f'Side view {tracer} trace started · E={energy:g} eV{c_caption} · {number_rays:,} rays · {config["optics_mode"]}')
            self._sync_activity()
            def read_trace():
                completed = False
                try:
                    for line in process.stdout:
                        for segment in line.rstrip('\r\n').split('\r'):
                            if self.EVENT_PREFIX in segment:
                                try:event=json.loads(segment.split(self.EVENT_PREFIX,1)[1].strip())
                                except json.JSONDecodeError:self.queue.put(('log',segment))
                                else:
                                    self.queue.put(('sideview_event', event))
                                    if persistent and event.get('type') == 'sideview_trace_finished':
                                        completed = True
                                        return
                            elif segment:self.queue.put(('log',segment))
                finally:
                    code = 0
                    if not completed:
                        code = process.wait()
                        for message in _runtime_cleanup_messages(config['rml_path'],process.pid):
                            self.queue.put(('log',message))
                    self.queue.put(('sideview_exit',code))
            threading.Thread(target=read_trace,name='beamline-sideview-output',daemon=True).start()
        except Exception as exc:
            messagebox.showerror('Trace beam',str(exc),parent=self.root)
            self._event_log('SideView trace: '+str(exc))

    def _open_sideview_trace(self,path=None):
        if self.busy:return
        if self._cooling_running:
            self.status.set('Wait for the FEM calculation to finish before opening a trace.')
            return
        if not path:
            path=ask_open_file(parent=self.root,title='Open a Side view trace',
                filetypes=[('Traced beam','*.json'),('All files','*')])
        if not path:return
        try:self._accept_sideview_trace(path,loaded=True)
        except Exception as exc:messagebox.showerror('Open trace',str(exc),parent=self.root)

    def _accept_sideview_trace(self,path,loaded=False):
        with Path(path).open(encoding='utf-8') as stream:data=json.load(stream)
        if not isinstance(data,dict) or not isinstance(data.get('layout'),dict):
            raise ValueError('The beam snapshot does not contain its matching geometry.')
        rml_loaded = not loaded or self._restore_saved_result_rml(data,path)
        self._sideview_trace_data=data
        self._sideview_archive_path=path
        self._sideview_trace_finished=True
        self.sideview_optics_mode.set(data.get('optics_mode','fast'))
        self.sideview_beam_mode.set('Traced rays')
        density_available=any(isinstance(s,dict) and s.get('density') for s in data.get('segments',[]))
        tracer,unit=('Internal','ph/s') if data.get('engine')=='internal' else ('RayUI','S0')
        self.sideview_trace_status.set(f'{tracer} · '+('Intensity snapshot' if density_available else 'RMS-only snapshot')+
            (' · common '+unit+'/mm colour scale' if density_available else '')+' · '+str(data.get('optics_mode','fast')))
        status='SideView ray snapshot opened' if loaded else 'SideView ray export completed'
        self.status.set(status if rml_loaded else status+' · matching RML unavailable')
        self.progress['value']=100
        self._event_log(('SideView ray snapshot opened: ' if loaded else 'SideView ray data saved: ')+str(path))
        self._sideview_changed()

    def _handle_sideview_event(self,event):
        self._last_activity=time.monotonic()
        kind=event.get('type',event.get('event','message'))
        message=event.get('message') or event.get('detail') or event.get('stage')
        if kind=='sideview_trace_finished':
            # Cancellation can race with the worker's completed-file notice.
            # Keep the previously accepted snapshot once Stop was requested.
            if getattr(self,'cancel_requested',False):return
            self._accept_sideview_trace(event.get('result_path') or event.get('path') or event.get('output_path') or self._sideview_trace_output)
        elif kind=='error':
            self.sideview_trace_status.set('Trace failed · '+str(message or 'see Run log'))
            self.status.set('SideView trace failed · see Run log')
            self._event_log('SideView trace: '+str(message or 'Unknown export error'))
            if event.get('traceback'):self._append_log(str(event['traceback']))
        elif kind=='cancelled':
            self.sideview_trace_status.set('Trace cancelled · previous completed snapshot retained.')
            self._event_log(str(message or 'SideView trace cancelled.'))
        else:
            stage=str(event.get('stage') or message or 'Side view')
            if stage!=getattr(self,'_stage_name',''):
                self._stage_name=stage
                self._stage_started=self._last_activity
                self.progress['value']=0
            if message:
                self.sideview_trace_status.set(str(message))
                self._event_log('SideView · '+str(message))
            if event.get('percent') is not None:self.progress['value']=float(event['percent'])
            self._update_stage_remaining(event,self._last_activity)

    def _finish_sideview_trace(self,code):
        if getattr(self, '_sideview_session', None) is not None:
            if code or self.cancel_requested or self.closing:
                self._close_sideview_session()
            else:
                self._sideview_idle = self.root.after(120000, self._close_sideview_session)
        if not self.cancel_requested and not self._sideview_trace_finished and code==0:
            try:self._accept_sideview_trace(self._sideview_trace_output)
            except Exception as exc:
                self._event_log('SideView trace result: '+str(exc))
        self.busy=False
        self.process=None
        self._monitor.set_worker_pid(None)
        self.remaining.set('Remaining  —')
        self.activity.set('Side view trace finished')
        if self.cancel_requested:
            self.status.set('SideView trace cancelled')
            self.sideview_trace_status.set('Trace cancelled · previous completed snapshot retained.')
        elif not self._sideview_trace_finished:
            self.status.set('SideView trace failed · see Run log')
            self.sideview_trace_status.set(f'Trace failed (exit {code}) · previous completed snapshot retained.')
        self._worker_kind='scan'
        self._sync_activity()

    def _render_sideview(self):
        self._sideview_notes = []
        self._sideview_schematic_export = None
        button = getattr(self,'sideview_notes_button',None)
        if button is not None:
            button.configure(state='disabled')
        try:
            beam_mode=self.sideview_beam_mode.get()
            traced=beam_mode=='Traced rays'
            traced_data=getattr(self,'_sideview_trace_data',None) if traced else None
            if traced:
                if not isinstance(traced_data,dict) or not isinstance(traced_data.get('layout'),dict):
                    raise ValueError('Select energy, c and rays, then choose Trace beam. A performance scan does not export these ray data.')
                # Each snapshot carries the geometry used by its tracer.
                layout=traced_data['layout']
                document=traced_data.get('rml_document') or {}
                source='Internal snapshot' if traced_data.get('engine')=='internal' else 'RayUI snapshot'
            else:
                document,controls,source = self._sideview_data()
                layout = build_beamline_layout(document,effective_controls=controls,schematic=beam_mode=='Schematic')
                self._prefill_sideview_trace_inputs(layout)
            ranges = layout.get('range_hints_m') or {}
            views = {name:ranges.get(key) for name,key in self.SIDEVIEW_SCOPES.items()
                     if key=='full' or ranges.get(key) is not None}
            elements = _layout_detail_elements(layout)
            front = ((traced_data or {}).get('controls') or {}).get('effective', {}).get('front_aperture')
            if front is None:
                front = _front_aperture(document)
            if front:
                opening = next((element for element in elements.values() if element['name'] == front['name']), None)
                if opening is not None:
                    elements = {f'Entrance aperture · {opening["name"]}': opening, **elements}
            views.update((name,_layout_element_scope(optic)) for name,optic in elements.items())
            selected = self.sideview_scope.get()
            if selected not in views:
                selected = 'Whole beamline'
                self.sideview_scope.set(selected)
            editor = getattr(self,'sideview_scope_editor',None)
            if editor is not None:
                editor.configure(values=tuple(views),state='readonly' if len(views)>1 else 'disabled')
            view_range = views[selected] if selected!='Whole beamline' else None
            detail_element = elements.get(selected)
            physical_detail = detail_element is not None and detail_element['kind'] in ('aperture','slit')
            if traced:
                if not self._sideview_width_toggle.winfo_manager():
                    self._sideview_width_toggle.pack(side='right', padx=(6,10), before=self._sideview_status_label)
                self._sideview_width_toggle.configure(state='disabled' if physical_detail else 'normal')
                if any(segment.get('density') for segment in traced_data.get('segments', ())):
                    if not self._sideview_tails_toggle.winfo_manager():
                        self._sideview_tails_toggle.pack(side='right', padx=(6,10), before=self._sideview_status_label)
                else:
                    self._sideview_tails_toggle.pack_forget()
            else:
                self._sideview_width_toggle.pack_forget()
                self._sideview_tails_toggle.pack_forget()
            canvas=self._sideview_figure()
            if beam_mode=='Schematic':
                export=dict(layout=layout,longitudinal_range=view_range,view_label=selected if view_range else None)
                figure=build_schematic_figure(figure=canvas,**export)
                self._sideview_schematic_export=export
            else:
                figure=build_sideview_figure(layout,figure=canvas,longitudinal_range=view_range,
                    traced_data=traced_data,detail_element=detail_element,
                    magnify_widths=self.sideview_magnify_widths.get(),
                    show_faint_tails=self.sideview_show_faint_tails.get())
            filename = (document.get('summary') or {}).get('filename') or 'RML beamline'
            caption = f'{source} · {filename}'
            if beam_mode=='Schematic':caption += ' · Schematic'
            if traced:
                energy=_workbench_finite(traced_data.get('energy_ev'))
                c_factor=_workbench_finite(traced_data.get('cff'))
                if math.isfinite(energy):caption += f' · {energy:g} eV'
                if math.isfinite(c_factor):caption += f' · c={c_factor:g}'
                caption += f" · {int(traced_data.get('number_rays',0)):,} launched rays"
            monitor = (traced_data or {}).get('experiment_target') if traced else (document.get('summary') or {}).get('target')
            if monitor:
                caption += f' · Experiment: {monitor}'
            reference = layout.get('reference') or {}
            if isinstance(reference,dict):
                text = reference.get('caption')
                caption += ' · '+str(text or 'RML reference geometry')
            elif reference:
                caption += ' · '+str(reference)
            warnings = list(layout.get('warnings') or [])
            if traced_data is not None:warnings.extend(traced_data.get('notes') or [])
            if traced_data is not None:warnings.extend(getattr(figure,'_beamline_trace_notes',[]) or [])
            compact_key=getattr(figure,'_beamline_compact_key',None)
            if compact_key:warnings.append(str(compact_key))
            warnings=list(dict.fromkeys(str(note) for note in warnings))
            if warnings:
                self._sideview_notes = [str(note) for note in warnings]
                if button is not None:
                    button.configure(state='normal')
                caption += f' · {len(warnings)} geometry note'+('s' if len(warnings)!=1 else '')+' available'
            self.sideview_caption.set(caption)
        except Exception as exc:
            # Replace an old plot instead of leaving stale geometry on screen.
            figure = Figure(figsize=(10,6),dpi=100,facecolor=paint.PANEL)
            axis = figure.add_subplot(111)
            axis.set_axis_off()
            unavailable='Traced rays unavailable' if getattr(self,'sideview_beam_mode',None) is not None and self.sideview_beam_mode.get()=='Traced rays' else 'Geometry unavailable'
            axis.text(.5,.56,unavailable,ha='center',va='center',
                      transform=axis.transAxes,fontsize=16,color=self.INK,fontweight='bold')
            axis.text(.5,.44,str(exc),ha='center',va='center',wrap=True,
                      transform=axis.transAxes,fontsize=10,color=paint.MUTED)
            self.sideview_caption.set(str(exc))
        self.plot_panels['sideview'].replace(figure)
        self.dirty['sideview'] = False

    def _build_rml_tab(self):
        tab = self.tabs['rml']
        bars = ttk.Frame(tab, style='Card.TFrame', padding=(10,6,10,3))
        bars.pack(fill='x')
        self._beamline_view = tk.StringVar(value='schematic')
        self._beamline_views = {}
        for column, (key, title) in enumerate((('schematic','Schematic'), ('parameters','Parameters'))):
            bars.columnconfigure(column, weight=1, uniform='beamline_views')
            ttk.Radiobutton(bars, text=title, value=key, variable=self._beamline_view,
                style='HeatView.TRadiobutton', command=self._show_beamline_view).grid(
                    row=0, column=column, sticky='ew', padx=(0,6 if column == 0 else 0))
            self._beamline_views[key] = ttk.Frame(tab, style='Card.TFrame')

        selection = ttk.Frame(tab, style='Card.TFrame', padding=(12,6,12,4))
        selection.pack(fill='x')
        selectors, selection = self._toolbar_groups(selection)
        self._beamline_group_choice, self._beamline_variant_choice = (
            self._build_beamline_selectors(selectors, 'Saved beamline'))
        self._beamline_new = ttk.Button(selection, text='New entry…', style='Primary.TButton', command=lambda: self._edit_beamline_entry())
        self._beamline_new.pack(side='left', padx=(0,6))
        _WorkbenchTooltip(self._beamline_new, 'Remember the active RML or group several RML files under one name.')
        self._beamline_edit = ttk.Button(selection, text='Edit entry…', style='Compact.TButton', command=lambda:
            self._edit_beamline_entry(self._beamline_group.get()))
        self._beamline_edit.pack(side='left', padx=(0,6))
        self._beamline_open = ttk.Button(selection, text='Open RML…', style='Compact.TButton', command=lambda: self._browse('rml_path'))
        self._beamline_open.pack(side='left')

        optics = ttk.Frame(tab, style='Card.TFrame', padding=(12,4,12,7))
        optics.pack(fill='x')
        self._beamline_optics = {}
        for key, title, help_text in (
            ('grating_line_density_l_mm','Grating [lines/mm]','Override the active grating density for the next calculation.'),
            ('exit_slit_height_mm','Exit slit gap [mm]','Set the vertical opening used by the next scan, Heatload or Beam comparison.'),
        ):
            label = ttk.Label(optics, text=title, style='Card.TLabel')
            label.pack(side='left', padx=(0,6))
            editor = ttk.Entry(optics, textvariable=self.variables[key], width=10)
            editor.pack(side='left')
            editor.bind('<FocusOut>', lambda _event: self._refresh_pgm_controls())
            reset = ttk.Button(optics, text='RML value', style='Compact.TButton',
                               command=lambda k=key: self._restore_rml_control(k))
            reset.pack(side='left', padx=(4,14))
            _parameter_help(editor, help_text, label)
            _WorkbenchTooltip(reset, 'Use the value imported from the active RML.')
            self._beamline_optics[key] = (editor, reset)
        self._beamline_slit_choice = ttk.Combobox(optics, textvariable=self.variables['exit_slit_element'],
                                                  state='readonly', width=25)
        _WorkbenchTooltip(self._beamline_slit_choice, 'Choose which downstream slit the gap applies to.')
        self._beamline_archive_note = ttk.Label(optics, text='Saved RML revision', style='Muted.TLabel')

        schematic = self._beamline_views['schematic']
        schematic_bar = ttk.Frame(schematic, style='Card.TFrame', padding=(12,6))
        schematic_bar.pack(fill='x')
        self._beamline_parameter_view = tk.StringVar(value='Key parameters')
        view_choice = ttk.Combobox(schematic_bar,textvariable=self._beamline_parameter_view,
                                  values=('Key parameters','Detailed'),state='readonly',width=17)
        view_choice.pack(side='left',padx=(0,12))
        view_choice.bind('<<ComboboxSelected>>',lambda _event:self._show_beamline_parameter_view())
        ttk.Label(schematic_bar, text='Element', style='Card.TLabel').pack(side='left', padx=(0,5))
        self._beamline_element_choice = ttk.Combobox(schematic_bar, state='disabled', width=22)
        self._beamline_element_choice.pack(side='left', padx=(0,10))
        self._beamline_element_choice.bind('<<ComboboxSelected>>', self._beamline_element_chosen)
        _WorkbenchTooltip(self._beamline_element_choice,
                          'Choose an element here or click its symbol in the optical sequence.')
        self._beamline_original_button = ttk.Button(schematic_bar,text='Use original',style='Compact.TButton',
                                                    command=self._use_original_beamline)
        self._beamline_canvas = tk.Canvas(schematic, height=174, background=self.BG, highlightthickness=0)
        self._beamline_scroll = ttk.Scrollbar(schematic, orient='horizontal', command=self._beamline_canvas.xview)
        self._beamline_canvas.configure(xscrollcommand=self._beamline_scroll.set)
        self._beamline_canvas.pack(fill='x', padx=12)
        self._beamline_canvas.bind('<Configure>', lambda _event: self._draw_beamline_schematic())
        self._beamline_canvas.bind('<Button-1>', self._select_beamline_element)
        self._beamline_canvas.tag_bind('beamline_element', '<Enter>',
            lambda _event: self._beamline_canvas.configure(cursor='hand2'))
        self._beamline_canvas.tag_bind('beamline_element', '<Leave>',
            lambda _event: self._beamline_canvas.configure(cursor=''))
        self._beamline_selected_index = None
        self._beamline_element_revision = None
        self._beamline_details = ttk.Frame(schematic, style='Card.TFrame', padding=(12,0,12,12))
        self._beamline_details.pack(fill='both', expand=True)
        self._beamline_element_caption = ttk.Label(self._beamline_details, style='Card.TLabel', padding=(0,5))
        self._beamline_element_caption.pack(fill='x')
        self._beamline_element_table = ttk.Frame(self._beamline_details, style='Card.TFrame')
        self._beamline_element_tree = self._build_rml_parameter_tree(self._beamline_element_table, 'Parameter')
        self._beamline_key_panel = ttk.Frame(self._beamline_details,style='Card.TFrame')
        actions = ttk.Frame(self._beamline_key_panel,style='Card.TFrame')
        actions.pack(fill='x')
        self._beamline_apply_parameters = ttk.Button(actions,text='Apply changes',style='Primary.TButton',
                                                     command=self._apply_beamline_parameters)
        self._beamline_apply_parameters.pack(side='left',padx=(0,6))
        self._beamline_discard_parameters = ttk.Button(actions,text='Discard edits',style='Compact.TButton',
                                                       command=self._reload_beamline_element)
        self._beamline_discard_parameters.pack(side='left',padx=(0,8))
        self._beamline_parameter_note = tk.StringVar()
        ttk.Label(actions,textvariable=self._beamline_parameter_note,style='Muted.TLabel',
                  wraplength=480).pack(side='left', fill='x',expand=True)
        self._beamline_key_form = form = _WorkbenchScrollForm(self._beamline_key_panel,auto_hide_scrollbar=True)
        form.frame.pack(fill='both',expand=True)
        self._beamline_key_fields = ttk.Frame(form.body,style='Card.TFrame')
        self._beamline_key_fields.grid(row=0,column=0,sticky='nw')
        self._build_beamline_contamination(form.body)
        form.body.bind('<Configure>', self._layout_beamline_parameter_columns, add='+')
        self._beamline_key_inputs = {}
        self._beamline_material_values = {}
        self._show_beamline_element_parameters()

        parameters = self._beamline_views['parameters']
        top = ttk.Frame(parameters, style='Card.TFrame', padding=12)
        top.pack(fill='x')
        ttk.Label(top, textvariable=self.rml_caption, style='Muted.TLabel', wraplength=780).pack(fill='x', pady=(0,9))
        search = ttk.Frame(top, style='Card.TFrame')
        search.pack(fill='x')
        caption=ttk.Label(search, text='Filter elements and parameters', style='Card.TLabel')
        caption.pack(side='left', padx=(0,8))
        self.rml_filter = tk.StringVar()
        query = ttk.Entry(search, textvariable=self.rml_filter)
        query.pack(side='left', fill='x', expand=True)
        _parameter_help(query,'Filter the displayed RML tree by text. Esc clears the filter.',caption)
        def reset_filter(_event=None):
            self.rml_filter.set('')
            return 'break'
        query.bind('<Escape>',reset_filter)
        clear_filter=ttk.Button(search,text='Clear filter',style='Compact.TButton',
                               command=reset_filter,state='disabled')
        clear_filter.pack(side='left',padx=(5,0))
        self.rml_reload_button = ttk.Button(search, text='Reload file', command=lambda: self._load_rml(show_error=True))
        self.rml_reload_button.pack(side='left', padx=(8,0))
        ttk.Button(search, text='Expand all', command=lambda: self._expand_tree(True)).pack(side='left', padx=(8,0))
        ttk.Button(search, text='Collapse all', command=lambda: self._expand_tree(False)).pack(side='left', padx=(6,0))
        def filter_changed(*_):
            clear_filter.configure(state='normal' if self.rml_filter.get() else 'disabled')
            self._populate_rml()
        self.rml_filter.trace_add('write',filter_changed)
        frame = ttk.Frame(parameters, style='Card.TFrame')
        frame.pack(fill='both', expand=True, padx=12, pady=(0,12))
        self.rml_tree = self._build_rml_parameter_tree(frame, 'Element / parameter')
        copy=ttk.Button(search,text='Copy row',style='Compact.TButton',command=self._copy_tree_value,state='disabled')
        copy.pack(side='left',padx=(6,0))
        self.rml_tree.bind('<<TreeviewSelect>>',lambda event:copy.configure(
            state='normal' if self.rml_tree.selection() else 'disabled'))
        self._show_beamline_view()

    def _build_rml_parameter_tree(self, frame, first_heading):
        tree = ttk.Treeview(frame, columns=('value','unit','comment'), show='tree headings', selectmode='browse')
        for col, label, width in [('#0',first_heading,290),('value','Value',250),
                                  ('unit','Unit',80),('comment','Comment / type',220)]:
            tree.heading(col, text=label)
            tree.column(col, width=width, minwidth=55, stretch=col != 'unit')
        vertical = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient='horizontal', command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        frame.rowconfigure(0,weight=1)
        frame.columnconfigure(0,weight=1)
        tree.grid(row=0,column=0,sticky='nsew')
        vertical.grid(row=0,column=1,sticky='ns')
        horizontal.grid(row=1,column=0,sticky='ew')
        tree.bind('<Control-c>', self._copy_tree_value)
        return tree

    def _show_beamline_view(self):
        key = self._beamline_view.get()
        for view, panel in self._beamline_views.items():
            if view == key:
                panel.pack(fill='both', expand=True)
            else:
                panel.pack_forget()
        if key == 'schematic':
            self._draw_beamline_schematic()

    def _draw_beamline_schematic(self):
        canvas = self._beamline_canvas
        canvas.delete('all')
        scale = self._ui_scale
        height = round(174*scale)
        if int(canvas.cget('height')) != height:
            canvas.configure(height=height)
        document = self._scan_rml_document() or {}
        components = document.get('components', ())
        revision = (document.get('summary', {}).get('path'), document.get('rml_sha256'))
        if revision != self._beamline_element_revision:
            self._beamline_element_revision = revision
            index = next((i for i,element in enumerate(components)
                          if _heat_kind(element,i) in _HEAT_REFLECTORS), 0 if components else None)
            self._beamline_selected_index = index
            self._beamline_element_choice.configure(values=[f'{i+1} · {element["name"]}'
                                                             for i,element in enumerate(components)],
                                                     state='readonly' if components else 'disabled')
            self._show_beamline_element_parameters(components[index] if index is not None else None)
        if self._beamline_selected_index is not None:
            self._beamline_element_choice.current(self._beamline_selected_index)
        else:
            self._beamline_element_choice.set('')
        if not components:
            canvas.create_text(16, 26, anchor='w', text='Open an RML or select a saved beamline.', fill=self.INK)
            canvas.configure(scrollregion=(0,0,canvas.winfo_width(),height))
            self._beamline_scroll.pack_forget()
            return
        step = 120
        width = max(canvas.winfo_width()/scale, step*len(components))
        left = (width-step*len(components))/2 + step/2
        axis = 60
        slit = self._pgm_controls.get('exit_slit_name')
        labels = {'source':'Source', 'grating':'Grating', 'mirror':'Mirror', 'crystal':'Crystal',
                  'slit':'Slit', 'aperture':'Aperture', 'imageplane':'Image plane', 'foil':'Filter'}
        for index, component in enumerate(components):
            x = left + index*step
            tags = (f'element_{index}', 'beamline_element')
            selected = index == self._beamline_selected_index
            kind = _heat_kind(component,index)
            role = 'Exit slit' if kind == 'slit' and component['name'] == slit else labels.get(kind,component['type'])
            if index:
                canvas.create_line(x-step+27, axis, x-31, axis, fill='#658298', width=2, arrow='last')
            ink = paint.AMBER
            canvas.create_oval(x-26, axis-26, x+26, axis+26,
                fill=paint.SELECTED if selected else paint.FIELD, outline=ink if selected else '', width=2, tags=tags)
            def line(*points):
                canvas.create_line(*points, fill=ink, width=2, tags=tags)
            if role == 'Source':
                line(x-17,axis, x-11,axis-9, x-5,axis+9, x+1,axis-9, x+7,axis+9, x+16,axis)
            elif role in ('Grating','Mirror'):
                line(x-15,axis+10, x+15,axis-10)
                if role == 'Grating':
                    for dx in (-10,-5,0,5,10):
                        y = axis-dx*.67
                        line(x+dx,y, x+dx+3,y+5)
                else:
                    line(x-12,axis+13,x+16,axis-6)
            elif role == 'Crystal':
                canvas.create_polygon(x,axis-15, x+16,axis, x,axis+15, x-16,axis,
                                      fill='', outline=ink, width=2, tags=tags)
                line(x-9,axis, x+9,axis)
            elif role in ('Aperture','Slit','Exit slit'):
                line(x-12,axis-14,x-12,axis-3,x+12,axis-3,x+12,axis-14)
                line(x-12,axis+14,x-12,axis+3,x+12,axis+3,x+12,axis+14)
            elif role == 'Image plane':
                canvas.create_rectangle(x-12,axis-13,x+12,axis+13,outline=ink,width=2,tags=tags)
                line(x-7,axis,x+7,axis)
                line(x,axis-8,x,axis+8)
            elif role == 'Filter':
                line(x-6,axis-14,x-6,axis+14)
                line(x+6,axis-14,x+6,axis+14)
            else:
                canvas.create_rectangle(x-10,axis-10,x+10,axis+10,outline=ink,width=2,tags=tags)
            canvas.create_text(x,98,width=round((step-12)*scale),anchor='n',text=component['name'],fill=self.INK,tags=tags)
            canvas.create_text(x,147,width=round((step-12)*scale),anchor='n',text=role,fill=ink,tags=tags)
        canvas.scale('all',0,0,scale,scale)
        canvas.configure(scrollregion=(0,0,round(width*scale),height))
        if round(width*scale) > canvas.winfo_width():
            self._beamline_scroll.pack(fill='x', padx=12, before=self._beamline_details)
        else:
            self._beamline_scroll.pack_forget()

    def _select_beamline_element(self, event):
        canvas = self._beamline_canvas
        x, y = canvas.canvasx(event.x), canvas.canvasy(event.y)
        for item in reversed(canvas.find_overlapping(x,y,x,y)):
            tags = canvas.gettags(item)
            if 'beamline_element' not in tags:
                continue
            index = int(tags[0].removeprefix('element_'))
            if index != self._beamline_selected_index:
                document = self._scan_rml_document()
                if document and index < len(document['components']):
                    self._set_beamline_element(index, document['components'][index])
            return

    def _beamline_element_chosen(self, _event=None):
        index = self._beamline_element_choice.current()
        document = self._scan_rml_document()
        if document and 0 <= index < len(document['components']):
            self._set_beamline_element(index, document['components'][index])

    def _set_beamline_element(self, index, component):
        if index != self._beamline_selected_index and (
                self._pending_beamline_parameters() or self._pending_beamline_contamination() is not None):
            if not messagebox.askokcancel('Discard edits?', 'Discard the unapplied edits to this element?',
                                          parent=self.root):
                self._beamline_element_choice.current(self._beamline_selected_index)
                return
        self._beamline_selected_index = index
        self._show_beamline_element_parameters(component)
        self._draw_beamline_schematic()

    def _build_beamline_contamination(self, parent):
        panel = ttk.Frame(parent,style='Card.TFrame')
        panel.grid(row=0,column=1,sticky='nw',padx=(24,0))
        self._beamline_contamination_panel = panel
        self._beamline_film_original = None
        self._beamline_film_materials = {label: material for material,(label,_) in contamination.MATERIALS.items()}
        ttk.Label(panel,text='Contamination',style='Section.TLabel').grid(row=0,columnspan=2,sticky='w')
        self._beamline_film_enabled = tk.BooleanVar()
        self._beamline_film_toggle = ttk.Checkbutton(panel,text='Enable surface film',
                                                     variable=self._beamline_film_enabled)
        self._beamline_film_toggle.grid(row=1,columnspan=2,sticky='w',pady=(8,5))
        self._beamline_film_material = tk.StringVar()
        self._beamline_film_density = tk.StringVar()
        self._beamline_film_thickness = tk.StringVar()
        material = ttk.Combobox(panel,textvariable=self._beamline_film_material,
                                values=tuple(self._beamline_film_materials),width=17,state='readonly')
        self._beamline_key_form.bind_combobox(material)
        material.bind('<<ComboboxSelected>>',self._set_beamline_film_density)
        density = ttk.Entry(panel,textvariable=self._beamline_film_density,width=18)
        thickness = ttk.Entry(panel,textvariable=self._beamline_film_thickness,width=18)
        self._beamline_film_editors = (material,density,thickness)
        for row,(label,editor) in enumerate(zip(
                ('Material','Density [g/cm³]','Thickness [nm]'), self._beamline_film_editors),start=2):
            ttk.Label(panel,text=label,style='Card.TLabel').grid(row=row,column=0,sticky='w',pady=3)
            editor.grid(row=row,column=1,sticky='ew',padx=(12,0),pady=3)
        ttk.Label(panel,text='Internal tracer only · RayUI ignores this film',
                  style='Muted.TLabel',wraplength=230,justify='left').grid(
                      row=5,columnspan=2,sticky='w',pady=(8,0))
        for variable in (self._beamline_film_enabled,self._beamline_film_material,
                         self._beamline_film_density,self._beamline_film_thickness):
            variable.trace_add('write',self._sync_beamline_parameter_actions)

    def _set_beamline_film_density(self, _event):
        material = self._beamline_film_materials[self._beamline_film_material.get()]
        self._beamline_film_density.set(f'{contamination.MATERIALS[material][1]:g}')

    def _show_beamline_contamination(self, film):
        self._beamline_film_original = film
        if film is None:
            self._beamline_contamination_panel.grid_remove()
            return
        self._beamline_contamination_panel.grid()
        self._beamline_film_enabled.set(film['enabled'])
        self._beamline_film_material.set(contamination.MATERIALS[film['material']][0])
        self._beamline_film_density.set(format(film['density'],'.16g'))
        self._beamline_film_thickness.set(format(film['thickness_nm'],'.16g'))

    def _layout_beamline_parameter_columns(self, _event=None):
        body = self._beamline_key_form.body
        film = self._beamline_contamination_panel
        if not film.winfo_manager() or body.winfo_width() <= 1:
            return
        # Leave room for the scroll form's horizontal padding.
        side_by_side = (self._beamline_key_fields.winfo_reqwidth()+film.winfo_reqwidth()+56
                        <= body.winfo_width())
        row, column = (0,1) if side_by_side else (1,0)
        if int(film.grid_info()['column']) != column:
            film.grid_configure(row=row,column=column,padx=(24,0) if side_by_side else 0,
                                pady=0 if side_by_side else (18,0))

    def _show_beamline_element_parameters(self, component=None):
        tree = self._beamline_element_tree
        tree.delete(*tree.get_children())
        self._beamline_key_inputs.clear()
        self._beamline_material_values.clear()
        form = self._beamline_key_form
        fields_panel = self._beamline_key_fields
        for child in fields_panel.winfo_children():
            child.destroy()
        self._beamline_parameter_note.set('')
        if component is None:
            self._show_beamline_contamination(None)
            self._beamline_element_caption.configure(text='Select an element to view its parameters.')
            self._show_beamline_parameter_view()
            return
        title = ' · '.join(dict.fromkeys((component['name'],component['type'])))
        self._beamline_element_caption.configure(text=title)
        for parameter in component['flat_parameters']:
            attributes = parameter['attributes']
            tree.insert('', 'end', text=parameter['path'],
                        values=(parameter['value'], attributes.get('unit',''), attributes.get('comment','')))
        tree.yview_moveto(0)
        tree.xview_moveto(0)
        kind = _heat_kind(component,self._beamline_selected_index)
        self._show_beamline_contamination(component.get('contamination',contamination.DEFAULT)
                                          if kind in ('mirror','grating') else None)
        fields = rml_editing.key_parameters(component,kind)
        for row,field in enumerate(fields):
            label = f'{field.label} [{field.unit}]' if field.unit else field.label
            label_widget = ttk.Label(fields_panel,text=label,style='Card.TLabel')
            label_widget.grid(row=row,column=0,sticky='w',pady=3)
            choices = dict(field.choices)
            variable = tk.StringVar(value=choices.get(field.text,field.text))
            material = field.key.startswith('material')
            if (choices or material) and field.editable:
                values = rml_editing.MATERIAL_PRESETS if material else tuple(choices.values())
                editor = ttk.Combobox(fields_panel,textvariable=variable,values=values,width=28)
                form.bind_combobox(editor)
                if material:
                    self._beamline_material_values[field.key] = rml_editing.material_symbol(field.text)
                    for event in ('<<ComboboxSelected>>', '<Return>', '<FocusOut>'):
                        editor.bind(event,lambda _,key=field.key:self._suggest_beamline_density(key),add='+')
            else:
                editor = ttk.Entry(fields_panel,textvariable=variable,width=30)
            editor.grid(row=row,column=1,sticky='w',padx=(12,0),pady=3)
            self._beamline_key_inputs[field.key] = (field,variable,editor,label_widget)
            variable.trace_add('write',lambda *_:self._sync_beamline_parameter_actions())
            if field.key.startswith('roughness'):
                _WorkbenchTooltip(editor,'Used by RAY-UI. Internal transport models smooth interfaces.')
            elif field.key == 'grazingIncAngle' and field.editable:
                _WorkbenchTooltip(editor,'Rotates the mirror about its local X axis. The reflected beam deflects by twice the grazing angle.')
            elif not field.editable:
                _WorkbenchTooltip(editor,'Reference value from the active RML.')
        if not fields:
            ttk.Label(fields_panel,text='The full parameter list is available under Detailed.',
                      style='Muted.TLabel').grid(row=0,column=0,sticky='w')
        form.canvas.yview_moveto(0)
        self._show_beamline_parameter_view()
        self._sync_beamline_parameter_actions()
        self.root.after_idle(self._layout_beamline_parameter_columns)

    def _show_beamline_parameter_view(self):
        self._beamline_element_table.pack_forget()
        self._beamline_key_panel.pack_forget()
        if self._beamline_selected_index is not None:
            panel = (self._beamline_element_table if self._beamline_parameter_view.get() == 'Detailed'
                     else self._beamline_key_panel)
            panel.pack(fill='both',expand=True)

    def _suggest_beamline_density(self, key):
        field, variable, _, _ = self._beamline_key_inputs[key]
        material = rml_editing.material_symbol(variable.get())
        if material == self._beamline_material_values[key]:
            return
        self._beamline_material_values[key] = material
        density_field, density, _, _ = self._beamline_key_inputs['density'+key.removeprefix('material')]
        original_material = rml_editing.material_symbol(field.text)
        density.set(density_field.text if material == original_material else rml_editing.suggested_density(material))

    def _pending_beamline_parameters(self):
        changes = {}
        for key,(field,variable,_,_) in self._beamline_key_inputs.items():
            choices = {label:value for value,label in field.choices}
            text = variable.get().strip()
            value = choices.get(text,text)
            if field.editable and value != field.text:
                changes[key] = value
        for key in changes.keys() & self._beamline_material_values.keys():
            if not changes[key]:
                continue
            density_key = 'density'+key.removeprefix('material')
            density = self._beamline_key_inputs[density_key][1].get().strip()
            if density and density != rml_editing.suggested_density(changes[key]):
                changes[density_key] = density
            else:
                changes.pop(density_key,None)
        return changes

    def _pending_beamline_contamination(self):
        original = self._beamline_film_original
        if original is None:
            return None
        film = dict(enabled=self._beamline_film_enabled.get(),
                    material=self._beamline_film_materials.get(self._beamline_film_material.get()),
                    density=self._beamline_film_density.get().strip(),
                    thickness_nm=self._beamline_film_thickness.get().strip())
        saved = dict(original,density=format(original['density'],'.16g'),
                     thickness_nm=format(original['thickness_nm'],'.16g'))
        return film if film != saved else None

    def _sync_beamline_parameter_actions(self, *_):
        blocked = self.busy or self._cooling_running or self._beamline_exact_rml is not None
        coating = self._beamline_key_inputs.get('surfaceCoating')
        coating_type = coating[1].get() if coating else ''
        visibility = {'Coating1': coating_type not in ('','Substrate only'),
                      'Coating2': coating_type in ('Multilayer','Multilayer with cap'),
                      'TopLayer': coating_type in ('Multilayer','Multilayer with cap')}
        for key,(field,_,editor,label) in self._beamline_key_inputs.items():
            visible = next((show for suffix,show in visibility.items() if key.endswith(suffix)),
                           key != 'numberLayer' or visibility['Coating2'])
            for widget in (label,editor):
                widget.grid() if visible else widget.grid_remove()
            editor.configure(state=('readonly' if field.choices else 'normal')
                             if field.editable and not blocked else 'disabled')
        self._beamline_film_toggle.configure(state='disabled' if blocked else 'normal')
        film_enabled = self._beamline_film_enabled.get() and not blocked
        for editor,state in zip(self._beamline_film_editors,('readonly','normal','normal')):
            editor.configure(state=state if film_enabled else 'disabled')
        pending = bool(self._pending_beamline_parameters()) or self._pending_beamline_contamination() is not None
        pending_note = 'Apply changes to use these values in calculations.'
        if pending and not self._beamline_parameter_note.get():
            self._beamline_parameter_note.set(pending_note)
        elif not pending and self._beamline_parameter_note.get() == pending_note:
            self._beamline_parameter_note.set('')
        self._beamline_apply_parameters.configure(state='normal' if pending and not blocked else 'disabled')
        self._beamline_discard_parameters.configure(state='normal' if pending else 'disabled')
        self._beamline_original_button.configure(state='disabled' if blocked else 'normal')

    def _reload_beamline_element(self):
        document = self._scan_rml_document()
        index = self._beamline_selected_index
        if document and index is not None:
            self._show_beamline_element_parameters(document['components'][index])

    def _apply_beamline_parameters(self):
        document = self._scan_rml_document()
        index = self._beamline_selected_index
        for key in self._beamline_material_values:
            self._suggest_beamline_density(key)
        changes = self._pending_beamline_parameters()
        film = self._pending_beamline_contamination()
        if (not document or index is None or (not changes and film is None) or self.busy
                or self._cooling_running or self._beamline_exact_rml):
            return
        summary = document['summary']
        original = Path(summary.get('original_path',summary['path']))
        directory = self._settings_file.with_name('rml_parameter_edits')
        component = document['components'][index]
        try:
            path = rml_editing.active_revision(directory,original)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != document['rml_sha256']:
                raise ValueError('The RML revision changed. Reload the file before applying edits.')
            incoming = None
            if 'grazingIncAngle' in changes:
                incoming = build_beamline_layout(document)['components'][index]['incident_direction']
            updated = rml_editing.revised_rml(content,index,component,changes,original=original,
                                             incoming=incoming,film=film)
            def validate_revision(revision):
                optic = inspect_rml(revision)['components'][index]
                if _heat_kind(optic,index) == 'mirror' and changes.keys() & {
                        'radius','longRadius','shortRadius','longHalfAxisA','shortHalfAxisB',
                        'entranceArmLength','exitArmLength','designGrazingIncAngle','grazingIncAngle'}:
                    _heat_mirror_surface(dict(name=optic['name'],type=optic['type'],parameters=_layout_parameters(optic)))
            rml_editing.save_revision(directory,original,updated,validate_revision)
        except (OSError,ValueError,TypeError,KeyError,ET.ParseError) as error:
            self._beamline_parameter_note.set(str(error))
            return
        controls = self._pgm_controls
        if 'lineDensity' in changes and component is document.get('grating'):
            self._rml_auto_fields.add('grating_line_density_l_mm')
        if 'openingHeight' in changes and component['name'] == controls.get('exit_slit_name'):
            self._rml_auto_fields.add('exit_slit_height_mm')
        if self._heat_front and index == self._heat_front['index']:
            for dim,keys in (('width',('openingWidth','totalWidth')),('height',('openingHeight','totalHeight'))):
                if changes.keys() & set(keys):
                    self._heat_values[f'front_{dim}_mm'].set(str(self._heat_front[f'{dim}_mm']))
        self._activate_beamline_rml(original,show_error=True)
        active = self._scan_rml_document()
        if active:
            self._set_beamline_element(index,active['components'][index])
            self._persist_settings()
            self.status.set(f'Beamline parameters applied · {component["name"]}')

    def _use_original_beamline(self):
        document = self._scan_rml_document()
        origin = (document or {}).get('summary',{}).get('original_path')
        if not origin or self.busy or self._cooling_running:
            return
        if not messagebox.askyesno('Use original RML?', 'Restore the original parameters for this beamline?',
                                   parent=self.root):
            return
        original = Path(origin)
        index = self._beamline_selected_index
        try:
            inspect_rml(original)
            rml_editing.use_original(self._settings_file.with_name('rml_parameter_edits'),original)
        except (OSError,ValueError,ET.ParseError) as error:
            messagebox.showerror('Use original RML',str(error),parent=self.root)
            return
        self._activate_beamline_rml(original,show_error=True)
        document = self._scan_rml_document()
        if document and index is not None and index < len(document['components']):
            self._set_beamline_element(index,document['components'][index])
        self._persist_settings()

    def _build_beamline_selectors(self, parent, group_label, *, label_style='Card.TLabel'):
        ttk.Label(parent, text=group_label, style=label_style).pack(side='left', padx=(0,6))
        group = ttk.Combobox(parent, textvariable=self._beamline_group, width=23, state='readonly')
        group.pack(side='left', padx=(0,12))
        group.bind('<<ComboboxSelected>>', self._beamline_group_changed)
        ttk.Label(parent, text='Variant', style=label_style).pack(side='left', padx=(0,6))
        variant = ttk.Combobox(parent, textvariable=self._beamline_variant, width=23, state='readonly')
        variant.pack(side='left', padx=(0,12))
        variant.bind('<<ComboboxSelected>>', self._beamline_variant_changed)
        return group, variant

    def _sync_beamline_library(self, *, update_selection=True):
        if not hasattr(self,'_beamline_group_choice'):
            return
        document = self._scan_rml_document() or {}
        summary = document.get('summary') or {}
        path = summary.get('original_path',summary.get('path'))
        archive = self._beamline_archive
        historical = bool(archive and path and rml_path_key(path) == rml_path_key(archive[0]))
        group = self._beamline_group.get()
        if update_selection:
            group, variant = find_beamline_variant(self._beamline_library,
                archive[1] if historical else path, group)
            self._beamline_group.set(group)
            self._beamline_variant.set(variant)
        blocked = self.busy or getattr(self,'_cooling_running',False)
        groups = sorted(self._beamline_library, key=str.casefold)
        variants = list(self._beamline_library.get(group,{}))
        self._beamline_group_choice.configure(values=groups, state='readonly' if groups and not blocked else 'disabled')
        self._beamline_variant_choice.configure(values=variants, state='readonly' if variants and not blocked else 'disabled')
        self._sync_workspace_beamline(path, blocked)
        changed = bool(summary.get('original_path'))
        self._workspace_beamline_status.configure(text=('RML · Changed' if changed else 'RML · Original') if document else '')
        if changed:
            if not self._beamline_original_button.winfo_manager():
                self._beamline_original_button.pack(side='right',padx=(0,6))
        else:
            self._beamline_original_button.pack_forget()
        self._sync_beamline_parameter_actions()
        self._beamline_edit.configure(state='normal' if group and not blocked else 'disabled')
        for button in (self._beamline_new,self._beamline_open):
            button.configure(state='disabled' if blocked else 'normal')
        if historical:
            self._beamline_archive_note.pack(side='left')
        else:
            self._beamline_archive_note.pack_forget()

    def _beamline_group_changed(self, _event=None):
        group = self._beamline_group.get()
        variants = self._beamline_library.get(group,{})
        if group and variants:
            preferred = find_beamline_variant({group:variants}, self.variables['rml_path'].get())[1]
            self._beamline_variant.set(preferred or next(iter(variants)))
            self._beamline_variant_changed()

    def _beamline_variant_changed(self, _event=None):
        if self.busy or getattr(self,'_cooling_running',False):
            self._sync_beamline_library()
            return
        path = self._beamline_library.get(self._beamline_group.get(),{}).get(self._beamline_variant.get())
        if not path:
            return
        try:
            inspect_rml(path)
        except (OSError,ValueError,ET.ParseError) as error:
            self._sync_beamline_library()
            messagebox.showerror('Open saved beamline', f'{path}\n\n{error}', parent=self.root)
            return
        self._activate_beamline_rml(path)
        self.status.set(f'Beamline loaded · {Path(path).name}')

    def _activate_beamline_rml(self, path, *, archive_origin=None, show_error=False, use_edits=True):
        self._beamline_archive = (str(path), str(archive_origin)) if archive_origin else None
        self._beamline_exact_rml = None if use_edits else rml_path_key(path)
        if self.variables['rml_path'].get().strip() != str(path):
            self.variables['rml_path'].set(str(path))
        if self._rml_job is not None:
            self.root.after_cancel(self._rml_job)
        if show_error:
            self._load_rml(show_error=True)
        else:
            self._load_rml()

    def _edit_beamline_entry(self, group=None):
        popup = tk.Toplevel(self.root)
        popup.withdraw()
        popup.transient(self.root)
        popup.title('Edit saved beamline' if group else 'Save a beamline')
        panel = _scroll_dialog(popup)
        document = self._scan_rml_document() or {}
        summary = document.get('summary') or {}
        active = summary.get('original_path',summary.get('path'))
        if self._beamline_archive and active == self._beamline_archive[0]:
            active = self._beamline_archive[1]
        name = tk.StringVar(value=group or (Path(active).stem if active else ''))
        ttk.Label(panel, text='Beamline name', style='Card.TLabel').pack(anchor='w')
        name_entry = ttk.Entry(panel, textvariable=name)
        name_entry.pack(fill='x', pady=(3,8))
        table = ttk.Treeview(panel, columns=('variant','file'), show='headings', selectmode='browse', height=5)
        table.heading('variant', text='Variant')
        table.heading('file', text='RML file')
        table.column('variant', width=_dialog_px(popup,155))
        table.column('file', width=_dialog_px(popup,330))
        table.pack(fill='both', expand=True)
        files = {}

        def add_path(path, label=None):
            key = rml_path_key(path)
            row = next((row for row, item in files.items() if rml_path_key(item) == key), None)
            if row is None:
                row = table.insert('', 'end', values=(label or Path(path).stem, Path(path).name))
                files[row] = path
            table.selection_set(row)
            table.see(row)

        for label, path in self._beamline_library.get(group,{}).items():
            add_path(path,label)
        if not group and active and Path(active).is_file():
            add_path(active)

        picker = ttk.Frame(panel, style='Card.TFrame', padding=(0,6,0,6))
        picker.pack(fill='x')
        def add_file():
            path = ask_open_file(parent=popup, title='Add a beamline RML',
                initialdir=self._picker_directory('rml_path'), filetypes=[('RAY Beamline','*.rml *.xml')])
            if path:
                try:
                    inspect_rml(path)
                    add_path(path)
                except (OSError,ValueError,ET.ParseError) as error:
                    messagebox.showerror('Add RML', str(error), parent=popup)

        def remove_variant():
            for row in table.selection():
                files.pop(row)
                table.delete(row)

        ttk.Button(picker, text='Add RML…', command=add_file).pack(side='left', padx=(0,5))
        ttk.Button(picker, text='Remove variant', command=remove_variant).pack(side='left')
        label = tk.StringVar()
        location = tk.StringVar()
        ttk.Label(panel, text='Variant name', style='Card.TLabel').pack(anchor='w')
        variant_entry = ttk.Entry(panel, textvariable=label)
        variant_entry.pack(fill='x', pady=(3,3))
        ttk.Label(panel, textvariable=location, style='Muted.TLabel', wraplength=_dialog_px(popup,485)).pack(anchor='w')

        def select_variant(_event=None):
            rows = table.selection()
            label.set(table.set(rows[0], 'variant') if rows else '')
            location.set(files[rows[0]] if rows else '')
            variant_entry.configure(state='normal' if rows else 'disabled')

        def rename_variant(*_):
            rows = table.selection()
            if rows:
                table.set(rows[0], 'variant', label.get())

        select_variant()
        table.bind('<<TreeviewSelect>>', select_variant)
        label.trace_add('write', rename_variant)

        def save_entry(remove=False):
            entries = dict(self._beamline_library)
            entries.pop(group, None)
            title = name.get().strip()
            if not remove:
                labels = [table.set(row, 'variant').strip() for row in files]
                if len({item.casefold() for item in labels}) != len(labels) or title in entries:
                    messagebox.showerror('Save beamline', 'Choose unique names for the beamline and its variants.',
                                         parent=popup)
                    return
                entries[title] = dict(zip(labels,files.values()))
            try:
                self._beamline_library = save_beamline_library(self._beamline_library_file,entries)
            except (OSError,ValueError) as error:
                messagebox.showerror('Save beamline', str(error), parent=popup)
                return
            if not remove:
                self._beamline_group.set(title)
            self._sync_beamline_library()
            self._refresh_optic_geometry_warnings()
            popup.destroy()

        actions = ttk.Frame(panel, style='Card.TFrame', padding=(0,12,0,0))
        actions.pack(fill='x')
        if group:
            remove = ttk.Button(actions, text='Remove saved entry', command=lambda: save_entry(remove=True))
            remove.pack(side='left')
            _WorkbenchTooltip(remove, 'Remove the dropdown entry and keep all RML files.')
        ttk.Button(actions, text='Save entry', style='Accent.TButton', command=save_entry).pack(side='right')
        ttk.Button(actions, text='Cancel', command=popup.destroy).pack(side='right', padx=6)
        popup.bind('<Escape>', lambda _event: popup.destroy())
        _show_workbench_anchored_dialog(popup, self._beamline_edit if group else self._beamline_new)
        name_entry.focus_set()

    def _load_rml(self, show_error=False):
        self._rml_job = None
        self._invalidate_sideview()
        variable = self.variables.get('rml_path')
        text = variable.get().strip() if variable is not None else ''
        if not text:
            self.rml_document = None
            self._input_rml_document = None
            self._refresh_pgm_controls()
            self.rml_caption.set('No beamline loaded · all imported values are read-only.')
            self._populate_rml()
            self._sync_activity()
            return
        path = Path(text).expanduser()
        if path.is_dir():
            matches = sorted(child for child in path.iterdir() if child.is_file() and child.suffix.lower()=='.rml')
            if len(matches)!=1:
                self.rml_document = None
                self._input_rml_document = None
                self._refresh_pgm_controls()
                self.rml_caption.set(f'{len(matches)} RML files in this folder · select a beamline in Files.')
                self._populate_rml()
                self._sync_activity()
                return
            path = matches[0]
            previous = self._suspend
            self._suspend = True
            variable.set(str(path))
            self._suspend = previous
        try:
            original = path.expanduser().resolve()
            if rml_path_key(original) != getattr(self,'_beamline_exact_rml',None):
                self._beamline_exact_rml = None
                path = rml_editing.active_revision(self._settings_file.with_name('rml_parameter_edits'),original)
            self.rml_document = inspect_rml(path)
            if path.resolve() != original:
                self.rml_document['summary']['original_path'] = str(original)
            try:
                source_kind(self.rml_document['source']['type'])
            except ValueError:
                source_type=str(self.rml_document['source'].get('type') or 'unknown')
                friendly=(f'The selected RML uses the source type “{source_type}”, which this workbench cannot calculate.\n\n'
                    'Supported source types are Gaussian Undulator, Undulator Source (WAVE) and Dipole. Select an RML with one of these sources, '
                    'or change the source element in RAY-UI and reload the file.')
                self._input_rml_document=self.rml_document
                self._pgm_rml_identity=os.path.normcase(str(path.resolve()))
                self._refresh_pgm_controls()
                self.rml_caption.set(f'{path.name} · unsupported source type: {source_type}')
                self._populate_rml()
                self._sync_activity()
                identity=(str(path.resolve()).casefold(),self.rml_document.get('rml_sha256'))
                show_warning=show_error or identity!=getattr(self,'_unsupported_source_warning_identity',None)
                self._unsupported_source_warning_identity=identity
                if show_warning:
                    messagebox.showwarning('Unsupported source in RML',friendly,parent=self.root)
                return
            self._unsupported_source_warning_identity=None
            self._input_rml_document = self.rml_document
            self._pgm_rml_identity = os.path.normcase(str(path.resolve()))
            self._refresh_pgm_controls()
            self._sync_dcm_sampling()
            if hasattr(self, '_misalignment_tab'):
                self._misalignment_tab.refresh(auto_prepare=self.right_tabs.select() == str(self.tabs.get('misalignment')))
            try:self._prefill_sideview_trace_inputs(build_beamline_layout(self.rml_document,effective_controls=self._pgm_controls))
            except (ValueError,TypeError,KeyError):pass
            self.rml_caption.set(f'{path.name} · active RML values')
            self._populate_rml()
            self._sync_activity()
        except Exception as exc:
            self.rml_document = None
            self._input_rml_document = None
            self._refresh_pgm_controls()
            self.rml_caption.set(f'Could not read the RML: {exc}')
            self._populate_rml()
            self._sync_activity()
            if show_error:
                messagebox.showerror('Load beamline',str(exc),parent=self.root)

    @staticmethod
    def _mono_model_label(document):
        if not isinstance(document,dict):
            return 'Mono detected: —'
        summary=document.get('summary') or {}
        controls=document.get('pgm_controls') or {}
        try:
            if _heat_ml_pair(document) is not None:
                return 'Mono detected: ML-PGM'
        except (TypeError,ValueError,KeyError,IndexError):
            pass
        mono=str(summary.get('monochromator_type') or controls.get('monochromator_type') or '').upper()
        if mono=='DCM' or controls.get('dcm_available'):
            return 'Mono detected: DCM'
        if mono=='PGM' or controls.get('pgm_available'):
            return 'Mono detected: PGM'
        return 'Mono detected: unknown'

    def _populate_rml(self):
        document=self._scan_rml_document()
        self._sync_beamline_library()
        if hasattr(self,'_beamline_canvas') and self._beamline_view.get() == 'schematic':
            self._draw_beamline_schematic()
        mono_label = self._mono_model_label(document)
        if hasattr(self,'mono_model_caption'):
            self.mono_model_caption.set(mono_label)
            if document:
                self._workspace_beamline_tip.text = (
                    document['summary']['path'] + '\n' + self.mono_model_caption.get())
        mono = mono_label.removeprefix('Mono detected: ')
        self._refresh_home_beamline(document, mono)
        self._set_home_pgm_available(not document or mono in ('PGM', 'ML-PGM'))
        self.point_identity_changed(document)
        self._refresh_source_document()
        if hasattr(self,'heatload_run_button'):
            self._refresh_heatload_document()
        if not hasattr(self, 'rml_tree'):
            return
        self.rml_tree.delete(*self.rml_tree.get_children())
        document = self.rml_document
        if not document:
            return
        query = self.rml_filter.get().strip().lower()
        def contains(value):
            return not query or query in json.dumps(value, ensure_ascii=False, default=str).lower()
        def add(parent, key, value, depth=0, force=False):
            if not force and not contains({str(key):value}):
                return
            direct_match = bool(query and query in str(key).lower())
            force_children = force or direct_match
            if isinstance(value, dict):
                is_parameter = any(k in value for k in ('id','parameter')) and any(k in value for k in ('value','text'))
                title = str(value.get('id', value.get('parameter',key))) if is_parameter else str(key)
                if is_parameter:
                    raw = value.get('value',value.get('text',''))
                    shown = json.dumps(raw,ensure_ascii=False) if isinstance(raw,(dict,list)) else str(raw)
                    attributes = value.get('attributes',{})
                    node = self.rml_tree.insert(parent,'end',text=title,
                        values=(shown, value.get('unit',attributes.get('unit','')),
                                value.get('comment',attributes.get('comment',''))),open=bool(query))
                    for subkey, subvalue in value.items():
                        if subkey not in ('id','parameter','value','text','unit','comment'):
                            add(node,subkey,subvalue,depth+1,force_children)
                    if isinstance(raw,(dict,list)):
                        add(node,'Structure',raw,depth+1,force_children)
                    return
                name = value.get('name')
                if name and not isinstance(name,(dict,list)):
                    title = f'{key} · {name}'
                node = self.rml_tree.insert(parent,'end',text=title,
                    values=('',value.get('unit','') if not isinstance(value.get('unit'),(dict,list)) else '',
                            str(value.get('type',''))),open=depth<1 or bool(query))
                for subkey,subvalue in value.items():
                    add(node,subkey,subvalue,depth+1,force_children)
            elif isinstance(value,(list,tuple)):
                node = self.rml_tree.insert(parent,'end',text=f'{key} ({len(value)})',open=depth<1 or bool(query))
                for index,subvalue in enumerate(value):
                    subkey = subvalue.get('name',subvalue.get('id',str(index+1))) if isinstance(subvalue,dict) else str(index+1)
                    add(node,subkey,subvalue,depth+1,force_children)
            else:
                self.rml_tree.insert(parent,'end',text=str(key),values=(str(value) if value is not None else '—','',''))
        for key,value in document.items():
            add('',key,value)

    def _expand_tree(self, expanded):
        def walk(parent=''):
            for item in self.rml_tree.get_children(parent):
                self.rml_tree.item(item,open=expanded)
                walk(item)
        walk()

    def _copy_tree_value(self,event=None):
        tree = event.widget if event is not None else self.rml_tree
        selection = tree.selection()
        if selection:
            item = tree.item(selection[0])
            self.root.clipboard_clear()
            self.root.clipboard_append('\t'.join([item['text'],*(str(v) for v in item['values'])]))

    def _append_log(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', text.rstrip('\r\n')+'\n')
        # Keep a responsive GUI even during long scans with verbose RAY output.
        if int(self.log.index('end-1c').split('.')[0]) > 12000:
            self.log.delete('1.0','2000.0')
        self._follow_log()
        self.log.configure(state='disabled')

    def _follow_log(self):
        if self._log_follow.get():
            self.log.see('end')

    def _copy_log(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.log.get('1.0','end-1c'))
        self.status.set('Run log copied')

    def _show_scan_plan(self):
        if self.busy:
            return
        try:
            self._clear_scan_input_error()
            if not self._resolve_rml_selection():
                return
            fixed_c = self._fixed_c_curve()
            bragg_preview = self._default_bragg_curve()
            if bragg_preview:
                # Count one setting per energy. The actual c(E) is found at run time.
                settings = dict(self._checked_scan_grid(self._raw_config()), mode='PRECISION', c_values=[2.25])
                positions = 'energies with individual On Bragg settings'
            elif fixed_c:
                settings = self._curve_scan_settings(self._checked_scan_grid(self._raw_config()))
                positions = f"energies at c = {float(settings['c_values'][0]):g}"
            else:
                self._apply_pending_c_range()
                settings = self._checked_scan_grid(self._raw_config())
                positions = 'energies' if self._energy_only_scan() else 'energy/c positions'
            settings['refine_absorption_edges'] = False
            if bragg_preview or 'energy' in self._fresh_results:
                import tempfile
                with tempfile.TemporaryDirectory(prefix='beamline-plan-') as folder:
                    plan = scan_preflight(dict(settings, output_dir=folder), self.scan_engine.get())
            else:
                plan = scan_preflight(settings, self.scan_engine.get())
        except _EnergyInputError as error:
            self._show_scan_input_error(error)
            return
        except (OSError, ValueError, ImportError, ET.ParseError) as error:
            messagebox.showerror('Scan plan', str(error), parent=self.root)
            return
        lines = [
            f"{plan['grid_points']:,} configured {positions}",
            'Cache reuse depends on the calculated Bragg settings.' if bragg_preview else
            f"{plan['cache_positions']:,} compatible cached positions on this grid",
            f"Up to {plan['new_trace_upper_bound']:,} new exact points",
            f"{plan['rays_per_trace']:,} initial rays or samples per point",
        ]
        if plan['bounded_survey']:
            lines.append('The SURVEY budget covers new traces on the base grid, for refinement and for validation. Cached traces are reused.')
        if edge_plan := plan['edge_refinement']:
            lines.append(f"{edge_plan['added_points']:,} additional absorption-edge energies · accurate Internal optics.")
        if not bragg_preview and plan['ml_bragg_band']:
            lines.append(f"Bragg detail targets Δc {plan['ml_flank_step']:g} within ±{plan['ml_flank_span']:g} in c.")
            lines.append(f"Full local sampling would take up to {plan['ml_flank_targets']:,} positions "
                         'on the band and flanks, before range limits and cache reuse.')
        if plan['source_only_flux_queries']:
            lines.append('The final reuse count depends on the selected source harmonics.')
        if plan['adaptive_rays']:
            lines.append('Adaptive ray counts may grow within the per-point settings.')
        messagebox.showinfo('Scan plan', '\n'.join(lines), parent=self.root)

    def _empty_scan_cache(self):
        """Remove compatible exact points for the selected tracer and RML."""
        if self.busy:
            return
        try:
            config=validate_config(self._raw_config(),require_files=False)
            rml_path=resolve_rml_path(config['rml_path'])
            document=inspect_rml(rml_path)
            engine=self.scan_engine.get()
            output_dir=Path(config['output_dir']).expanduser().resolve()
            ray_cache=None
            if engine != _SCAN_INTERNAL:
                ray_cache=result_paths(inspect_beamline(rml_path),config['mode'],config)[0]
            internal_db=output_dir/'internal_point_cache.sqlite3'
            internal_scope=None
            if engine in (_SCAN_INTERNAL,'Compare'):
                ml_pair=_heat_ml_pair(document)
                controls=_internal_scan_controls(document,config)
                cache_meta=dict(beamline=document,optics_mode=config['optics_mode'],source_band='0.1% full width',
                                effective_controls=controls,config=config)
                if ml_pair is not None:
                    cache_meta['ml_scan']='fixed energy/c'
                internal_scope=_internal_cache_scope(cache_meta)
            internal_count=0
            if internal_scope is not None and internal_db.is_file():
                import sqlite3
                with contextlib.closing(sqlite3.connect(internal_db,timeout=5)) as db:
                    scope_prefix=json.dumps([internal_scope])[:-1]
                    row=db.execute('SELECT COUNT(*) FROM points WHERE substr(key,1,?)=?',
                                   (len(scope_prefix),scope_prefix)).fetchone()
                    internal_count=int(row[0]) if row else 0
            ray_targets=[] if ray_cache is None else [ray_cache,ray_cache.with_suffix(ray_cache.suffix+'.tmp')]
            ray_existing=[path for path in ray_targets if path.is_file()]
            if not internal_count and not ray_existing:
                messagebox.showinfo('Empty point cache','No exact-point cache exists for the selected tracer, RML and output folder.',parent=self.root)
                return
            parts=[]
            if internal_count:
                parts.append(f'{internal_count:,} compatible Internal point records')
            if ray_existing:
                parts.append(f'{len(ray_existing)} RAY cache file(s)')
            description=' and '.join(parts)
            if not messagebox.askyesno(
                'Empty point cache',
                f'Remove {description} for the selected tracer, RML and output folder? '
                'The next scan will recalculate those points. Saved results, exports and source-profile caches will be kept.',
                parent=self.root,
            ):
                return
            deleted_internal=0
            if internal_count:
                import sqlite3
                with contextlib.closing(sqlite3.connect(internal_db,timeout=30)) as db:
                    scope_prefix=json.dumps([internal_scope])[:-1]
                    cursor=db.execute('DELETE FROM points WHERE substr(key,1,?)=?',
                                      (len(scope_prefix),scope_prefix))
                    deleted_internal=cursor.rowcount
                    db.commit()
            for path in ray_existing:
                path.unlink()
            deleted=[]
            if deleted_internal:
                deleted.append(f'{deleted_internal:,} Internal points')
            if ray_existing:
                deleted.append('RAY cache files')
            summary=' and '.join(deleted) or 'no cache entries'
            self._append_log(f'Exact-point cache cleared: {summary}')
            self.activity.set('Point cache cleared · the next scan will recalculate its exact points.')
            messagebox.showinfo('Empty point cache',f'Cleared {summary}. Start a scan to recalculate the points.',parent=self.root)
        except Exception as error:
            messagebox.showerror('Empty point cache',str(error),parent=self.root)

    def _choose_thermal_elements(self):
        document = self._scan_rml_document()
        if not document or self.busy:
            return
        popup=tk.Toplevel(self.root)
        popup.withdraw()
        popup.title('Heatload effects · optics and materials')
        popup.transient(self.root)
        panel=_scroll_dialog(popup)
        ttk.Label(panel,text='Check the optics to deform and choose their FEM substrates.',
                  style='Card.TLabel').pack(anchor='w',pady=(0,8))
        table=ttk.Frame(panel,style='Card.TFrame')
        table.pack(fill='x')
        table.columnconfigure(0,weight=1)
        ttk.Label(table,text='Deform optic',style='Card.TLabel').grid(row=0,column=0,sticky='w')
        ttk.Label(table,text='FEM material',style='Card.TLabel').grid(row=0,column=1,sticky='w',padx=(10,0))
        flags,choices={},{}
        identity=document['rml_sha256']
        materials=self._thermal_materials.setdefault(identity,{})
        for row,item in enumerate(_cooling_optics(heatload_elements(document)),1):
            index=item['index']
            flags[index]=tk.BooleanVar(popup,value=index in self.thermal_selection)
            ttk.Checkbutton(table,text=f"{item['name']} · {item['kind']}",
                            variable=flags[index]).grid(row=row,column=0,sticky='w',pady=2)
            choices[index]=tk.StringVar(popup,value=materials.get(index,'Si'))
            editor=ttk.Combobox(table,textvariable=choices[index],values=tuple(THERMAL_MATERIALS),
                                 width=12,state='readonly')
            editor.grid(row=row,column=1,sticky='w',padx=(10,0))
        geometry_row=ttk.Frame(panel,style='Card.TFrame')
        geometry_row.pack(fill='x',pady=(5,0))
        geometry_row.columnconfigure(0,weight=1)
        notice=self._build_optic_geometry_warning(geometry_row,_dialog_px(popup,410))
        notice.grid(row=0,column=0,sticky='ew')
        self._bind_optic_geometry_selection(notice,document,flags)
        ttk.Label(panel,text='See Cooling & deformation → Material properties for the curves and temperature limits.',
                  style='Muted.TLabel',wraplength=_dialog_px(popup,430),justify='left').pack(anchor='w',pady=(8,0))
        def apply():
            if self.thermal_input_hash==identity and not self.busy and not self._cooling_running:
                updated={index:choice.get() for index,choice in choices.items()
                         if choice.get()!=materials.get(index,'Si')}
                if updated:
                    materials.update(updated)
                    self._cooling_input_changed(updated)
                self.thermal_selection={index for index,value in flags.items() if value.get()}
                self._sync_activity()
                self._refresh_optic_geometry_warnings()
            popup.destroy()
        buttons=ttk.Frame(panel,style='Card.TFrame')
        buttons.pack(fill='x',pady=(10,0))
        ttk.Button(buttons,text='Apply',style='Primary.TButton',command=apply).pack(side='right')
        ttk.Button(buttons,text='Cancel',command=popup.destroy).pack(side='right',padx=5)
        popup.bind('<Escape>',lambda _:popup.destroy())
        _show_workbench_anchored_dialog(popup,self.thermal_elements_button)

    def _configure_thermal_sweep(self,mode):
        if self.busy or self._cooling_running:
            return
        document=self._scan_rml_document()
        if not document:
            return
        full=mode=='full'
        pair=_heat_ml_pair(document)
        title='Transient full scan' if full else 'Transient hysteresis scan'
        optics=_transient_optics(document)
        defaults=dict(SCAN_DEFAULTS,energy_precision_meV=energy_precision.TARGET_MEV)
        try:
            if full:
                config=validate_config(self._raw_config(),require_files=False)
                harmonics=_full_scan_harmonics(config['harmonics'])
                ranges=_full_scan_tuning_ranges(source_radiation_parameters(document),harmonics)
                defaults.update(start_eV=max(config['energy_min_ev'],min(low for low,_ in ranges.values())),
                                stop_eV=min(config['energy_max_ev'],max(high for _,high in ranges.values())),
                                step_eV=config['energy_step_ev'],harmonic=', '.join(map(str,harmonics)))
            elif pair:
                source=source_radiation_parameters(document)
                harmonic=source['reference_harmonic']
                if harmonic%2==0:
                    harmonic=3
                low,high=_full_scan_tuning_ranges(source,[harmonic])[harmonic]
                energy=heatload_operating_defaults(document)['energy_eV']
                defaults.update(start_eV=max(low,energy-250.),stop_eV=min(high,energy+250.),harmonic=harmonic)
        except ValueError as error:
            messagebox.showerror(title,str(error),parent=self.root)
            return
        saved=self._thermal_sweep_settings.get((mode,document['rml_sha256']),{})
        defaults.update(saved)
        popup=tk.Toplevel(self.root)
        popup.withdraw()
        popup.title(title)
        popup.transient(self.root)
        actions = ttk.Frame(popup,style='Card.TFrame',padding=(14,6,14,10))
        actions.pack(side='bottom',fill='x')
        panel=_scroll_dialog(popup)
        description=('After the shutter-closed pre-hold, the scan runs up and holds at each harmonic change.'
                     if full else 'After the shutter-closed pre-hold, the scan runs up, holds, runs back and holds again.')
        ttk.Label(panel,text=description,
                  style='Card.TLabel',wraplength=_dialog_px(popup,390)).grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,8))
        fields={}
        for row,(key,label) in enumerate((
                ('start_eV','Lower energy [eV]'),('stop_eV','Upper energy [eV]'),
                ('harmonic','Allowed harmonics' if full else 'Undulator harmonic'),('cff','Fixed c'),
                ('rate_eV_s','Scan rate [eV/s]'),('hold_s','Hold at each harmonic change [s]' if full else 'Hold at each end [s]'),
                ('step_eV','Maximum energy step [eV]'),('prehold_s','Shutter-closed pre-hold [s]'),
                ('energy_precision_meV','Energy precision ± [meV]')),1):
            if key=='cff' and pair:
                ttk.Label(panel,text='PGM tuning',style='Card.TLabel').grid(row=row,column=0,sticky='w',pady=3)
                ttk.Label(panel,text='Bragg auto',style='Card.TLabel').grid(row=row,column=1,sticky='w',padx=(12,0))
                continue
            default=defaults[key]
            var=fields[key]=tk.StringVar(popup,value=default if isinstance(default,str) else f'{default:g}')
            ttk.Label(panel,text=label,style='Card.TLabel').grid(row=row,column=0,sticky='w',pady=3)
            entry=ttk.Entry(panel,textvariable=var,width=16 if full and key=='harmonic' else 12)
            entry.grid(row=row,column=1,sticky='w',padx=(12,0))
            if key=='prehold_s':
                _parameter_help(entry,'Positive values open the shutter at the end of the hold. '
                                'Use 0 to start in thermal equilibrium at the first operating point.')
            if key=='energy_precision_meV':
                _parameter_help(entry,'Target half-width of the estimated 95% interval for the offset and warm minus cold. '
                                'Only unresolved operating points receive extra rays, up to 16 batches and 8,388,608 starts.')
        ttk.Label(panel,text='Deform optics (Si)',style='Card.TLabel').grid(row=10,column=0,sticky='nw',pady=(5,0))
        optic_panel=ttk.Frame(panel,style='Card.TFrame')
        optic_panel.grid(row=10,column=1,sticky='w',padx=(12,0),pady=(5,0))
        default_optics=saved.get('elements')
        if default_optics is None:
            m2=next((item for item in optics if re.search(r'\bM2\b',item['name'],re.I)), optics[0])
            default_optics=pair or [m2['index']]
        selected={}
        for item in optics:
            index=item['index']
            selected[index]=tk.BooleanVar(popup,value=index in default_optics)
            label=f"{item['name']} · Grating" if item['kind']=='grating' else item['name']
            ttk.Checkbutton(optic_panel,text=label,variable=selected[index]).pack(anchor='w')
        notice=self._build_optic_geometry_warning(panel,_dialog_px(popup,390))
        notice.grid(row=11,column=0,columnspan=2,sticky='ew',pady=(5,0))
        self._bind_optic_geometry_selection(notice,document,selected)
        ttk.Label(panel,text='Sampling controls both broadband heat maps and ray statistics. Optics controls '
                  'the optical weighting in the focus comparison. The load uses the RML response.',
                  style='Muted.TLabel',wraplength=_dialog_px(popup,390)).grid(row=12,column=0,columnspan=2,sticky='w',pady=8)
        errors=tk.StringVar(popup)
        ttk.Label(panel,textvariable=errors,style='Muted.TLabel',wraplength=_dialog_px(popup,390)).grid(
            row=13,column=0,columnspan=2,sticky='w')

        def run():
            try:
                raw={key:value.get().strip() for key,value in fields.items()}
                settings={key:float(value.replace(',','.')) for key,value in raw.items() if key!='harmonic'}
                if not math.isfinite(settings['energy_precision_meV']) or settings['energy_precision_meV']<=0.:
                    raise ValueError('Enter a positive energy precision in meV.')
                prehold_duration(settings)
                settings['bragg']=bool(pair)
                if full:
                    settings['harmonics']=_full_scan_harmonics(re.split(r'[,;\s]+',raw['harmonic']))
                    _full_scan_energy_grid(settings,source_radiation_parameters(document))
                else:
                    settings['harmonic']=float(raw['harmonic'])
                    scan_grid(settings)
                settings['mode']=mode
                settings['elements']=[index for index,value in selected.items() if value.get()]
                if not settings['elements']:
                    raise ValueError('Select at least one optic to deform.')
                self._cooling_parameters()
            except ValueError as error:
                errors.set(str(error))
                return
            if not full:
                settings['harmonic']=int(settings['harmonic'])
            self._thermal_sweep_settings[mode,document['rml_sha256']]=dict(settings,**(
                {'harmonic':', '.join(map(str,settings['harmonics']))} if full else {}))
            popup.destroy()
            self.start_calculation(point_action='thermal_sweep',thermal_sweep=settings)

        ttk.Button(actions,text='Run full scan' if full else 'Run round trip',style='Run.TButton',command=run).pack(side='right')
        ttk.Button(actions,text='Cancel',command=popup.destroy).pack(side='left')
        popup.bind('<Escape>',lambda _:popup.destroy())
        _show_workbench_anchored_dialog(popup,self._thermal_sweep_buttons[mode])

    def _map_refinement_field(self):
        view = self.scan_views['map'].get()
        return 'beamline_flux' if view==self.overview_label else self.scan_view_fields.get(view)

    def _sync_map_refinement(self):
        if not hasattr(self,'_refine_button'):
            return
        if self._energy_result_view.get()!='map':
            self._refine_button.pack_forget()
            return
        if not self._refine_button.winfo_manager():
            self._refine_button.pack(side='left',padx=(0,5))
        bundle = self.result
        field = self._map_refinement_field()
        enabled = (not self.busy and self._displayed_scan_path and _completed_pgm_map(bundle)
                   and bundle['metadata'].get('engine')==_SCAN_INTERNAL
                   and field in RESULT_FIELDS and field!='source_flux'
                   and np.any(np.isfinite(bundle['fields'].get(field,np.nan))))
        self._refine_button.configure(state='normal' if enabled else 'disabled')

    def _start_map_refinement(self,level):
        if not self.busy:
            self.start_calculation(refinement=dict(level=level,field=self._map_refinement_field(),
                                                   previous=self._displayed_scan_path))

    def _sync_edge_refinement(self,_event=None):
        if not hasattr(self,'_edge_refine_curve'):
            return
        material = self._edge_refine_material
        self._edge_refine_selection = None
        self._edge_refine_curve.configure(state='disabled')
        material.configure(state='disabled')
        if self.busy:
            return
        if (self._energy_result_view.get() != '2d' or not self._displayed_scan_path
                or not edge_refinement_candidate(self.result)):
            self._edge_refine_hint.set('Run or open an Internal energy curve first.')
            return
        bundle = self.result
        if self._edge_refine_bundle is not bundle:
            self._edge_refine_options = edge_refinement_targets(bundle,self._scan_rml_document())
            material.configure(values=tuple(self._edge_refine_options))
            self._edge_refine_bundle = bundle
        if not self._edge_refine_options:
            material.set('No material edges in this curve')
            self._edge_refine_hint.set('')
            return
        material.configure(state='readonly')
        selected = material.get()
        edges = self._edge_refine_options.get(selected)
        if edges is None:
            material.set('Select material')
            self._edge_refine_hint.set('')
            return
        cfg = dict(bundle['metadata']['config'],refine_absorption_edges=True)
        _, detail = _scan_energy_sampling(cfg,bundle['metadata']['beamline'],
            base_energies=bundle['energies'],edges=edges)
        count = detail['added_points']
        if count:
            hint = f'{count:,} new energy points'
            if cfg['optics_mode'] != 'accurate':
                hint += ' · switches to accurate optics'
            self._edge_refine_hint.set(hint)
            self._edge_refine_selection = dict(previous=self._displayed_scan_path,material=selected)
            self._edge_refine_curve.configure(state='normal')
        else:
            self._edge_refine_hint.set('This selection is already covered by the curve grid.')

    def _start_edge_refinement(self):
        self._sync_edge_refinement()
        if self._edge_refine_selection:
            self.start_calculation(edge_refinement=self._edge_refine_selection)

    def start_calculation(self,single=False,point_action=None,thermal_sweep=None,*,on_bragg=False,
                          refinement=None,edge_refinement=None):
        if self.busy:
            return
        try:
            self._clear_scan_input_error()
            previous_scan = (refinement or edge_refinement or {}).get('previous')
            if previous_scan:
                original = self.result['metadata']
                settings = dict(original['config'],output_dir=self.variables['output_dir'].get())
                rml = find_result_rml(original,previous_scan,self.variables['rml_path'].get(),BASE_DIR/'files',
                                      snapshot_directory=self._settings_file.with_name('rml_revisions'))
                if rml is None:
                    raise ValueError('The RML snapshot used by the original scan is required to refine it.')
                settings['rml_path'] = str(rml)
            else:
                if not self._resolve_rml_selection():
                    return
                if not (single or point_action or on_bragg):
                    on_bragg = self._default_bragg_curve()
                    single = self._fixed_c_curve() and not on_bragg
                    if not single and not on_bragg:
                        self._apply_pending_c_range()
                settings=self._raw_config()
                if not point_action:
                    settings=self._checked_scan_grid(settings)
            thermal = point_action in ('thermal','thermal_sweep')
            engine = _SCAN_INTERNAL if thermal or on_bragg or previous_scan else 'Compare' if point_action=='compare' else self.scan_engine.get()
            settings['refine_absorption_edges'] = bool(edge_refinement)
            thermal_effects = None
            if point_action=='thermal':
                if not self.thermal_selection or self._cooling_running:
                    raise ValueError('Select optics while the FEM is idle.')
                temperature,conductivity=self._cooling_parameters()
                thermal_effects=dict(temperature=temperature,conductivity=conductivity,
                                     elements=sorted(self.thermal_selection),
                                     sampling=self._heat_values['sampling'].get())
                thermal_effects['optic_profiles']=self._optic_profiles(self._scan_rml_document(),
                                                                     self.thermal_selection)
            if thermal_sweep is not None:
                temperature,conductivity=self._cooling_parameters()
                thermal_sweep.update(temperature=temperature,conductivity=conductivity,
                                     sampling=self._heat_values['sampling'].get())
                thermal_sweep['optic_profiles']=self._optic_profiles(self._scan_rml_document(),
                                                                    thermal_sweep['elements'])
                for key in ('current_mA','front_width_mm','front_height_mm'):
                    thermal_sweep[key]=self._heat_values[key].get().strip()
            native = engine != _SCAN_INTERNAL
            point = None
            if point_action or not native:
                settings['rml_path']=str(resolve_rml_path(settings['rml_path']))
                document=inspect_rml(Path(settings['rml_path']))
                if engine == 'Compare':
                    _require_comparison_gap(document, settings)
                if on_bragg:
                    if _heat_ml_pair(document) is None:
                        raise ValueError('On Bragg requires an ML-PGM with a multilayer premirror and grating.')
                    settings['mode'] = 'PRECISION'
                if point_action=='thermal' and document['rml_sha256'] != self.thermal_input_hash:
                    self._load_rml()
                    raise ValueError('The RML changed. Select the optics again.')
                if point_action=='thermal':
                    materials=self._thermal_materials.get(self.thermal_input_hash,{})
                    selected={}
                    for optic in _cooling_optics(heatload_elements(document)):
                        index=optic['index']
                        if index in self.thermal_selection:
                            material=materials.get(index,'Si')
                            selected[index]=material
                    thermal_effects['materials']=selected
                    for key in ('current_mA','front_width_mm','front_height_mm'):
                        thermal_effects[key]=self._heat_values[key].get().strip()
                if point_action and thermal_sweep is None:
                    defaults=heatload_operating_defaults(document)
                    energy_var=self._thermal_energy if thermal else self.point_energy
                    c_var=self._thermal_c if thermal else self.point_c
                    energy_text=energy_var.get().strip()
                    batch=comparison_energies(energy_text or [defaults['energy_eV']]) if thermal else []
                    energy=batch[0] if thermal else _energy_input_number(
                        energy_text or defaults['energy_eV'], 'point_energy', 'a photon energy in eV')
                    internal_ml = engine == _SCAN_INTERNAL and _heat_ml_pair(document) is not None
                    cff = None
                    if (document['pgm_controls']['pgm_available'] or internal_ml) and not (thermal and internal_ml):
                        c_text = c_var.get().strip() or defaults['c_factor'] or _as_sequence(settings['c_values'],float)[0]
                        cff = (float(c_text) if thermal else
                               _energy_input_number(c_text, 'point_c', 'a c value', above=1.))
                    if not math.isfinite(energy) or energy<=0 or (cff is not None and (not math.isfinite(cff) or cff<=1)):
                        raise ValueError('Enter a positive energy and a PGM c greater than one.')
                    point=dict(energies_eV=batch,cff=cff) if len(batch)>1 else dict(energy=energy,cff=cff)
                    if point_action == 'point' and engine == _SCAN_INTERNAL:
                        point['all_element_footprints'] = True
                    if point_action in ('point', 'compare'):
                        settings = self.transfer_point(settings, energy)
                        settings = dict(settings, energy_min_ev=energy, energy_max_ev=energy,
                                        energy_step_ev=DEFAULT_CONFIG['energy_step_ev'],
                                        c_values=[cff if cff is not None else DEFAULT_CONFIG['c_values'][0]],
                                        mode='PRECISION')
                    energy_var.set(', '.join(format(value,'.12g') for value in (batch or [energy])))
                    if cff is not None:c_var.set(f'{cff:.12g}')
                if point_action and engine != _SCAN_RAY:
                    settings=dict(settings,mode='PRECISION')
                    if engine=='Compare' or thermal:
                        settings['adaptive_rays']=False
            if single:
                if self._dcm_scan():
                    raise ValueError('A DCM scan has only an energy axis.')
                config=validate_config(self._curve_scan_settings(settings),require_files=native)
                self.point_c.set(f"{config['c_values'][0]:.12g}")
                self._persist_settings()
            else:
                config=validate_config(settings,require_files=native)
                if not point_action and native:
                    self._set_config(config)
                    self._persist_settings(config)
            output_dir = Path(config['output_dir']).expanduser().resolve()
            self.run_dir = output_dir / ('run_'+_gui_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            self.run_dir.mkdir(parents=True, exist_ok=False)
            self.cancel_file = self.run_dir / 'cancel.requested'
            request = {'config':config,'result_dir':str(self.run_dir),'cancel_file':str(self.cancel_file)}
            scope = 'thermal' if thermal else 'energy'
            fresh = scope in self._fresh_results and not previous_scan
            request.update(engine=engine,point=point,fresh_calculation=fresh,
                           previous=self._displayed_scan_path if point and not thermal and not fresh else None)
            if (engine == _SCAN_INTERNAL and config['mode'] == 'SURVEY' and not point and not on_bragg
                    and not fresh and not edge_refinement
                    and config['ml_survey_use_monodesign']):
                design = getattr(self,'_mono_design',None)
                if design is not None and design.result is not None:
                    request['ml_survey_guide'] = str(design.result['directory'])
            if refinement:
                request['refinement'] = refinement
            if edge_refinement:
                request['edge_refinement'] = edge_refinement
            if on_bragg:
                request['on_bragg'] = True
                self.scan_engine.set(_SCAN_INTERNAL)
            if thermal:
                request['rml_sha256'] = document['rml_sha256']
                if thermal_sweep is not None:
                    request['thermal_sweep'] = thermal_sweep
                else:
                    request['thermal_effects'] = thermal_effects
            self._show_point_on_finish=bool(point) and not thermal
            self._running_comparison=engine=='Compare'
            request_file = self.run_dir / 'request.json'
            request_file.write_text(json.dumps(request,indent=2,ensure_ascii=False),encoding='utf-8')
            kwargs = {'stdout':subprocess.PIPE,'stderr':subprocess.STDOUT,'text':True,
                      'encoding':'utf-8','errors':'replace','bufsize':1}
            if os.name == 'nt':
                kwargs['creationflags'] = getattr(subprocess,'CREATE_NO_WINDOW',0) | getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
            else:
                kwargs['start_new_session'] = True
            kwargs['env']=worker_environment()
            if engine==_SCAN_INTERNAL and point is None:
                kwargs['env'].update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                                     BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            self.process = subprocess.Popen(workbench_command(WORKBENCH_ENTRY,'--worker',str(request_file)),**kwargs)
            self._worker_kind='scan'
            self._running_thermal=thermal
            self._scan_started_with = _scan_input_identity(self)
            if not thermal:
                kind = 'point' if point else 'curve' if single or self._energy_only_scan() else 'map'
                self.scan_context.start(kind, archived=bool(previous_scan or on_bragg), action=point_action)
            self.busy = True
            if fresh:
                self._fresh_run_started(scope)
            self.cancel_requested = False
            self._cancel_at = None
            self.started = time.monotonic()
            self._stage_started = self.started
            self._stage_name = 'Prepare beamline and scan'
            self._last_activity = self.started
            self.activity.set('Worker started · preparing beamline and scan')
            self._monitor.set_worker_pid(self.process.pid,ray_executable=config['ray_executable'])
            self.progress['value'] = 0
            self.status.set('Preparing the Heatload comparison…' if thermal else 'Preparing the scan…')
            self.remaining.set('Remaining  —')
            self._terminal_event = False
            self._worker_result_path = None
            self._reset_live_previews(reset_views=not thermal and not previous_scan)
            if thermal:
                self._thermal_result = self._thermal_result_path = None
                self._thermal_detail_points.clear()
                self._thermal_detail_row.pack_forget()
                self._thermal_view.set('')
                self._draw_thermal_comparison()
            elif not previous_scan:
                self.scan_wait_text.set('Preparing the energy scan…')
                self._set_scan_waiting(True)
                self.result_caption.set('Waiting for '+engine)
            self._reset_execution_status()
            self._overview_index=-1
            self._overview_skipped.clear()
            self._reset_stage_eta()
            bragg=thermal and bool(_heat_ml_pair(document))
            stages = (transient_stages(bragg) if thermal_sweep is not None else
                      _thermal_comparison_stages(bragg, 'energies_eV' in point) if thermal else
                      _point_scan_stages(engine,bragg_alignment=on_bragg,experiment_footprint=on_bragg)
                      if point or engine==_SCAN_INTERNAL else None)
            if refinement:
                stages = ['Select refinement points','Internal spectral trace','Apply map refinement','Finalize / save']
            self._set_stage_plan(config['mode']=='SURVEY',stages)
            self._append_log('\n'+str(_gui_datetime.now().astimezone())+'  Scan started')
            self._append_log(f"{config['mode']} / {config['optics_mode']} · {config['rml_path']}")
            self._sync_activity()
            process = self.process
            def read_output():
                try:
                    for line in process.stdout:
                        line = line.rstrip('\r\n')
                        # Progress printouts may use carriage returns rather than newlines.
                        for segment in line.split('\r'):
                            if self.EVENT_PREFIX in segment:
                                raw = segment.split(self.EVENT_PREFIX,1)[1].strip()
                                try:
                                    self.queue.put(('event',json.loads(raw)))
                                except json.JSONDecodeError:
                                    self.queue.put(('log',segment))
                            elif segment and not re.match(r'^\[\s*\d+/\s*\d+',segment.strip()):
                                self.queue.put(('log',segment))
                finally:
                    code=process.wait()
                    for message in _runtime_cleanup_messages(config['rml_path'],process.pid):
                        self.queue.put(('log',message))
                    self.queue.put(('exit',code))
            threading.Thread(target=read_output,name='beamline-worker-output',daemon=True).start()
        except _EnergyInputError as error:
            self._show_scan_input_error(error)
        except Exception as exc:
            messagebox.showerror('Start scan', str(exc), parent=self.root)
            self._append_log(str(exc))

    def cancel_calculation(self):
        if not self.busy or self.cancel_requested:
            return
        if self._worker_kind == 'monodesign':
            self._mono_design.cancel_calculation()
            return
        self.cancel_requested = True
        self._cancel_at = time.monotonic()
        try:
            self.cancel_file.touch()
        except OSError as exc:
            self._append_log(f'Cancellation signal: {exc}')
            self._force_stop()
        if getattr(self,'_worker_kind','scan')=='sideview':
            self.status.set('Stopping the SideView trace…')
            self.sideview_trace_status.set('Stopping · previous completed ray snapshot is retained.')
            self._append_log('Side view trace cancellation requested.')
        elif getattr(self,'_worker_kind','scan')=='source':
            self.status.set('Stopping the source calculation…')
            self.source_status.set('Stopping · previous source result is retained.')
            self._append_log('Source cancellation requested. The radiation worker will stop.')
        elif getattr(self,'_worker_kind','scan')=='heatload':
            label = self._heat_run_label
            self.status.set(f'Stopping {label.lower()}…')
            self._heat_status.set(f'Stopping {label.lower()}…')
            self._append_log(f'{label} cancellation requested.')
        elif self._running_thermal:
            self.status.set('Stopping the Heatload comparison…')
            self._append_log('Heatload comparison cancellation requested.')
        else:
            self.status.set('Stopping · saving completed points…')
            self._append_log('Cancellation requested. RAY processes will stop; completed points remain in the cache.')
        self._sync_activity()

    def _force_stop(self):
        process = self.process
        if process is None or process.poll() is not None:
            return
        self._append_log('The worker did not stop in time. Terminating this scan’s process tree.')
        def stop():
            try:
                if os.name == 'nt':
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=10)
                else:
                    os.killpg(process.pid,_gui_signal.SIGKILL)
            except (OSError,subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
        threading.Thread(target=stop,name='beamline-stop-tree',daemon=True).start()
        self._cancel_at = None

    def _event_log(self, message):
        if not message:
            return
        text = f"[{_gui_datetime.now().strftime('%H:%M:%S')}] {message}"
        if text == getattr(self,'_last_event_log',None):
            return
        self._last_event_log = text
        if hasattr(self,'log'):
            self._append_log(text)

    @staticmethod
    def _is_partial_result(bundle):
        metadata = (bundle or {}).get('metadata') or {}
        return bool(metadata.get('partial') or metadata.get('preview') or metadata.get('is_partial'))

    def _reset_live_previews(self,terminal=False,state=None,*,reset_views=True):
        """Invalidate old I/O without allowing its eventual reply to touch Tk."""
        previous = getattr(self,'_preview_generation',0)
        self._preview_generation = previous+1
        self._preview_pending = self._preview_latest_notice = None
        self._preview_last_applied = 0.0
        self._preview_last_sequence = 0
        self._preview_terminal_state = state if terminal else None
        if not terminal and reset_views:
            self._reset_plot_views()
        # An older loader still owns this slot until it returns. Starting a new
        # run cannot create an unbounded set of overlapping NPZ reads.
        if not hasattr(self,'_preview_inflight'):
            self._preview_inflight = None
        displayed = getattr(self,'_displayed_preview_generation',None)
        self._displayed_preview_generation = None
        if state and displayed==previous and self._is_partial_result(getattr(self,'result',None)):
            self.result = dict(self.result,metadata=dict(self.result['metadata'],preview_state=state))
            self._update_result_captions(self.result,preview_state=state)
            for key in ('2d','map'):
                if key in self.dirty:
                    self.dirty[key] = True
            self._render_current()

    def _queue_result_preview(self,event):
        if getattr(self,'_terminal_event',False) or not getattr(self,'busy',False):
            return
        path = event.get('result_path',event.get('path'))
        if not path or event.get('completed')==0:
            return
        previous = getattr(self,'_preview_latest_notice',None) or {}
        try:
            sequence = int(event.get('preview_sequence',event.get('sequence',int(previous.get('sequence',0))+1)))
        except (TypeError,ValueError,OverflowError):
            return
        if sequence<=max(getattr(self,'_preview_last_sequence',0),int(previous.get('sequence',0))):
            return
        notice = dict(path=str(path),sequence=sequence,
                      generation=getattr(self,'_preview_generation',0),terminal_state=None)
        self._preview_latest_notice = notice
        self._preview_pending = notice

    def _finish_live_previews(self,state):
        """Freeze the newest checkpoint after cancellation or failure."""
        latest = getattr(self,'_preview_latest_notice',None)
        self._reset_live_previews(terminal=True,state=state)
        if latest is not None:
            self._preview_pending = dict(latest,generation=self._preview_generation,terminal_state=state)

    def _start_preview_load(self,now=None):
        notice = getattr(self,'_preview_pending',None)
        if getattr(self,'closing',False) or not notice or getattr(self,'_preview_inflight',None) is not None:
            return
        terminal = notice.get('terminal_state')
        if not terminal and (getattr(self,'_terminal_event',False) or not getattr(self,'busy',False)):
            return
        now = time.monotonic() if now is None else now
        if not terminal and now-getattr(self,'_preview_last_applied',0.0)<2.0:
            return
        self._preview_pending = None
        token = (notice['generation'],notice['sequence'])
        self._preview_inflight = token
        def read_preview():
            reply = dict(notice,bundle=None,error=None)
            try:
                bundle = load_result(notice['path'])
                # The writer atomically replaces one file. Reading a newer
                # complete snapshot is fine; an older sequence is never shown.
                actual = int(bundle.get('metadata',{}).get('preview_sequence',notice['sequence']))
                if actual<notice['sequence']:
                    raise ValueError('The preview file predates its notification.')
                reply.update(bundle=bundle,actual_sequence=actual)
            except Exception as error:
                reply['error'] = str(error)
            self.queue.put(('preview_loaded',reply))
        try:
            threading.Thread(target=read_preview,name='beamline-preview-loader',daemon=True).start()
        except Exception as error:
            self._preview_inflight=None
            self._preview_pending=notice
            self._report_gui_fault('Live preview loader',error)

    def _preview_loaded(self,reply):
        token = (reply.get('generation'),reply.get('sequence'))
        if token==getattr(self,'_preview_inflight',None):
            self._preview_inflight = None
        if getattr(self,'closing',False):
            return
        if reply.get('generation')!=getattr(self,'_preview_generation',0):
            return
        terminal = reply.get('terminal_state')
        if terminal:
            if terminal!=getattr(self,'_preview_terminal_state',None):
                return
        elif getattr(self,'_terminal_event',False) or not getattr(self,'busy',False):
            return
        if reply.get('error'):
            self._event_log('Live plot update skipped: '+str(reply['error']))
            return
        sequence = reply.get('actual_sequence',reply['sequence'])
        if sequence<=getattr(self,'_preview_last_sequence',0):
            return
        try:
            state = terminal or ('stopping' if self.cancel_requested else 'live')
            if _scan_input_changed(self):
                return
            bundle = reply['bundle']
            if bundle['metadata'].get('thermal_comparison'):
                self._accept_thermal_result(bundle,reply['path'],preview_state=state)
            else:
                self._accept_result(bundle,preview=True,preview_state=state)
                self._displayed_preview_generation = self._preview_generation
        except Exception as error:
            self._report_gui_fault('Live plot update',error)
            return
        self._preview_last_sequence = sequence
        self._preview_last_applied = time.monotonic()
        pending = getattr(self,'_preview_pending',None)
        if pending and pending.get('generation')==self._preview_generation and pending['sequence']<=sequence:
            self._preview_pending = None

    def _handle_event(self,event):
        kind = event.get('type',event.get('event','message'))
        now = time.monotonic()
        if kind=='stage_plan':
            self._set_stage_plan(bool(event.get('adaptive')),event.get('steps'))
        elif kind=='result_preview':
            self._queue_result_preview(event)
        elif kind=='execution_status':
            self._last_activity=now
            self._execution_status_event(event)
        elif kind=='ray_budget':
            self._last_activity=now
            self._ray_budget_event(event)
        elif kind in ('progress','stage','heartbeat','worker_status'):
            self._last_activity = now
            detail = event.get('message',event.get('detail',event.get('label',event.get('stage',''))))
            if kind=='stage':
                stage = str(event.get('stage') or detail or '')
                self._overview_stage(stage,event.get('skipped',False))
                if self.scan_waiting:
                    self.scan_wait_text.set(f'{stage}\nWaiting for the first completed scan point')
                if stage != getattr(self,'_stage_name',''):
                    self._stage_name = stage
                    self._stage_started = now
                    self.progress['value'] = 0
                    self.remaining.set('Stage remaining — estimating…')
                self._event_log('Stage: '+str(detail or stage))
            elif kind=='progress':
                if event.get('stage') and event['stage'] != getattr(self,'_stage_name',''):
                    self._stage_name = str(event['stage'])
                    self._stage_started = now
                    self.progress['value'] = 0
                completed,total = event.get('completed',event.get('done')),event.get('total')
                # Point events already carry a complete human-readable line.
                # Avoid duplicating counts/coordinates and showing both W01 and
                # its internal zero-based worker index in the same log entry.
                parts = [str(detail)] if detail else []
                if not event.get('message'):
                    if completed is not None and total:
                        parts.append(f'{completed}/{total}')
                    for key,label in (('worker_id','Worker'),('pid','PID'),('harmonic','H'),('energy_eV','E [eV]'),('cff','c')):
                        value = event.get(key)
                        if value is not None:
                            if key=='worker_id' and isinstance(value,int):
                                value += 1
                            parts.append(f'{label}={value}')
                self._event_log(' · '.join(parts))
            elif kind=='heartbeat':
                self._event_log(detail or 'RAY is working · waiting for a reply')
            elif kind=='worker_status':
                if detail:
                    history=getattr(self,'_worker_trace_log_times',None)
                    if history is None:
                        history={};self._worker_trace_log_times=history
                    if _workbench_trace_log_ready(event,history,now):
                        self._event_log(detail)
            if detail and not getattr(self,'cancel_requested',False):
                self.status.set(str(detail))
            completed,total = event.get('completed',event.get('done')),event.get('total')
            percent = event.get('percent')
            if percent is None and completed is not None and total:
                percent = 100.0*float(completed)/float(total)
            if percent is None and 'fraction' in event:
                percent = 100*float(event['fraction'])
            if percent is not None:
                self.progress['value'] = max(0,min(100,float(percent)))
            self._update_stage_remaining(event,now)
        elif kind in ('finished','done','result'):
            self._paint_stages('finished')
            self._terminal_event = True
            self._execution_outcome='completed'
            self.remaining.set('Remaining  —')
            self._reset_live_previews(terminal=True)
            self._worker_result_path = event.get('result_path',event.get('path',event.get('directory')))
            self._event_log(event.get('message') or 'Scan completed')
            if self._worker_result_path and _scan_input_changed(self):
                self.status.set('Beamline changed · previous scan saved without replacing the active view')
                self._event_log(f'Previous scan saved at {self._worker_result_path}')
            elif self._worker_result_path:
                try:
                    bundle=load_result(self._worker_result_path)
                    if bundle['metadata'].get('thermal_comparison'):
                        self._accept_thermal_result(bundle,self._worker_result_path)
                        self.status.set('Heatload comparison completed')
                    else:
                        if getattr(self,'_show_point_on_finish',False):
                            self.scan_views['2d'].set(_FOOTPRINT_VIEW)
                            if self.right_tabs.select()==str(self.tabs['energy']):
                                self._select_energy_view('2d')
                        self._displayed_scan_path=self._worker_result_path
                        self._accept_result(bundle)
                        self.status.set('Map refinement completed' if bundle['metadata'].get('map_refinements') else 'Scan completed')
                    self.progress['value'] = 100
                except Exception as exc:
                    self.status.set('Could not open the result')
                    self._append_log(_gui_traceback.format_exc())
                    if not self.closing:
                        messagebox.showerror('Load result',str(exc),parent=self.root)
        elif kind=='cancelled':
            self._paint_stages('cancelled')
            self._terminal_event = True
            self._execution_outcome='cancelled'
            self.remaining.set('Remaining  —')
            self._finish_live_previews('cancelled')
            if self._running_thermal:
                self.status.set('Heatload comparison cancelled')
            else:
                self.status.set('Cancelled · completed points saved in the cache')
            self._event_log(event.get('message') or 'Scan cancelled.')
        elif kind=='error':
            self._terminal_event = True
            self._paint_stages('failed')
            self._execution_outcome='failed'
            self.remaining.set('Remaining  —')
            self._finish_live_previews('failed')
            message = str(event.get('message','Unknown calculation error'))
            self.status.set('Heatload comparison failed · see Run log' if self._running_thermal else 'Scan failed · see Run log')
            self._event_log(message)
            if event.get('traceback'):
                self._append_log(str(event['traceback']))
            if not self.closing:
                messagebox.showerror('Calculation',message,parent=self.root)
        else:
            self._event_log(event.get('message',event.get('detail')))

    @staticmethod
    def _duration(seconds):
        seconds = max(0,int(seconds))
        hours,remainder = divmod(seconds,3600)
        minutes,seconds = divmod(remainder,60)
        return f'{hours:d}:{minutes:02d}:{seconds:02d}'

    def _update_stage_remaining(self,event,now=None):
        """Show an explicit ETA or estimate from cumulative stage progress."""
        now=time.monotonic() if now is None else float(now)
        stage=str(event.get('stage') or getattr(self,'_stage_name',''))
        if stage!=getattr(self,'_stage_eta_stage',None):
            self._reset_stage_eta()
            self._stage_eta_stage=stage
        if event.get('eta_reset'):
            self._point_eta_deadline = None
            self.remaining.set('Stage remaining — estimating…')
        eta=event.get('eta_seconds',event.get('eta_s',event.get('eta')))
        if isinstance(eta,(int,float)) and math.isfinite(eta):
            if event.get('eta_label'):
                self._point_eta_deadline = (now+max(0.,eta),event['eta_label'])
                self._display_point_eta(now)
                return
            self._point_eta_deadline = None
            qualifier=' ≈ ' if event.get('eta_estimated') else '  '
            scope='Stage remaining' if event.get('eta_scope')=='stage' else 'Remaining'
            self.remaining.set(scope+qualifier+self._duration(max(0.,float(eta))))
            return
        if self._point_eta_deadline is not None:
            return
        progress=None
        completed,total=event.get('completed',event.get('done')),event.get('total')
        if completed is not None and isinstance(total,(int,float)) and total>0:
            try:progress=100.*float(completed)/float(total)
            except (TypeError,ValueError,OverflowError):progress=None
        if progress is None:
            value=event.get('percent')
            if value is None and 'fraction' in event:
                try:value=100.*float(event['fraction'])
                except (TypeError,ValueError,OverflowError):value=None
            try:
                if value is not None:
                    progress=float(value)
            except (TypeError,ValueError,OverflowError):
                progress=None
        if progress is None or not math.isfinite(progress):
            if self._stage_eta_origin is None and event.get('type') in ('stage','progress'):
                self.remaining.set('Stage remaining — estimating…')
            return
        progress=max(0.,min(100.,progress))
        previous=self._stage_eta_progress
        if self._stage_eta_origin is None or (previous is not None and progress<previous-.02):
            # A restarted stage or a new count after a cache check starts a new sample.
            self._stage_eta_origin=now,progress
        started,initial=self._stage_eta_origin
        elapsed=now-started
        advanced=progress-initial
        if progress>=100.:
            self.remaining.set('Stage remaining  0:00:00')
        elif advanced>=5. and elapsed>=5.:
            # Completions arrive in groups from the worker pool. Measure over
            # the stage so the interval between two queued events has no weight.
            self.remaining.set('Stage remaining ≈ '+self._duration((100.-progress)*elapsed/advanced))
        else:
            self.remaining.set('Stage remaining — estimating…')
        self._stage_eta_progress=progress

    def _reset_stage_eta(self):
        self._stage_eta_stage=None
        self._stage_eta_progress=None
        self._stage_eta_origin=None
        self._point_eta_deadline=None

    def _display_point_eta(self,now):
        deadline,label = self._point_eta_deadline
        left = deadline-now
        value = ' ≈ '+self._duration(math.ceil(left)) if left>0. else ' — updating…'
        self.remaining.set(label+value)

    def _report_gui_fault(self,context,error):
        message=f'{context}: {type(error).__name__}: {str(error)[:350]}'
        if message==getattr(self,'_last_gui_fault',None):
            return
        self._last_gui_fault=message
        try:
            self._event_log(message+' · waiting for the next update')
        except Exception:
            pass

    def _poll(self):
        self._poll_id=None
        try:
            self._poll_once()
        except Exception as error:
            self._report_gui_fault('Controller update',error)
        finally:
            if not getattr(self,'_closed',False):
                try:
                    self._poll_id=self.root.after(100,self._poll)
                except Exception:
                    self._closed=True

    def _poll_once(self):
        if getattr(self,'_ai_queue',None) is not None:self._poll_ai_jobs()
        for _ in range(250):
            try:
                kind,payload = self.queue.get_nowait()
            except queue.Empty:
                break
            if kind == 'log':
                self._append_log(payload)
            elif kind == 'event':
                self._handle_event(payload)
            elif kind == 'preview_loaded':
                self._preview_loaded(payload)
            elif kind == 'sideview_event':
                try:self._handle_sideview_event(payload)
                except Exception as exc:self._event_log('SideView update: '+str(exc))
            elif kind == 'sideview_exit':
                self._finish_sideview_trace(payload)
            elif kind == 'source_event':
                self._handle_source_event(payload)
            elif kind == 'source_exit':
                self._finish_source_trace(payload)
            elif kind == 'gap_exit_flux':
                self._finish_gap_exit_flux(*payload)
            elif kind == 'heatload_event':
                self._handle_heatload_event(payload)
            elif kind == 'heatload_exit':
                self._finish_heatload(payload)
            elif kind == 'cooling_progress':
                self._cooling_status.set(payload)
            elif kind == 'cooling_done':
                results,errors,path,save_error=payload
                self._finish_cooling_calculation(results=results,errors=errors,path=path,save_error=save_error)
            elif kind == 'cooling_error':
                self._finish_cooling_calculation(error=payload)
            elif kind == 'exit':
                self.busy = False
                thermal = self._running_thermal
                self._running_thermal = False
                if self.scan_waiting:
                    self._set_scan_waiting(False)
                    if self.result is not None:
                        self._update_result_captions(self.result)
                        self._render_current()
                    else:
                        self.result_caption.set('No completed scan points')
                if not getattr(self,'_terminal_event',False):
                    self._execution_outcome='cancelled' if self.cancel_requested else 'failed'
                    self._paint_stages(self._execution_outcome)
                self._finish_execution_status()
                self.process = None
                self._monitor.set_worker_pid(None)
                self.activity.set('Heatload comparison worker finished' if thermal else 'Scan worker finished')
                self.remaining.set('Remaining  —')
                if not getattr(self,'_terminal_event',False):
                    self._finish_live_previews('cancelled' if self.cancel_requested else 'failed')
                    self.status.set('Cancelled' if self.cancel_requested else f'Worker exited (code {payload}) · see Run log')
                    if payload and not self.cancel_requested and not self.closing:
                        messagebox.showerror('Calculation',f'Worker exited with code {payload}.\nSee Run log for details.',parent=self.root)
                self._sync_activity()
                if thermal and self._thermal_result is None:
                    self._draw_thermal_comparison()
        now = time.monotonic()
        self._start_preview_load(now)
        if self.busy and self.started is not None:
            if self._point_eta_deadline is not None and not self._terminal_event and not self.cancel_requested:
                self._display_point_eta(now)
            self.elapsed.set('Elapsed  '+self._duration(now-self.started))
            stage_age = now-(self._stage_started or self.started)
            activity_age = now-(self._last_activity or self.started)
            self.activity.set(f'Stage: {self._stage_name} · {self._duration(stage_age)} · last update {int(activity_age)} s ago')
        if now >= self._next_resource_update:
            self._next_resource_update = now+0.8
            resource_sample=self._monitor.snapshot()
            execution=getattr(self,'_execution_snapshot',None)
            if self.busy and isinstance(execution,dict):
                for key in ('active_rays_total','active_rays_mean','active_ray_workers','active_rays_by_worker'):
                    resource_sample[key]=execution.get(key)
            else:
                resource_sample.update(active_rays_total=0.,active_rays_mean=0.,
                                       active_ray_workers=0,active_rays_by_worker=[])
            self.resource_pane.ingest(resource_sample,visible=self.right_tabs.select()==str(self.tabs['cpu']))
        if self.busy and self._cancel_at is not None and time.monotonic()-self._cancel_at > 18:
            self._force_stop()
        if self.closing and not self.busy:
            self._close_sideview_session()
            if self._mono_design is not None:
                self._mono_design.close(confirm=False)
            self._monitor.stop()
            self._cancel_performance_resizes()
            self._closed=True
            self.root.destroy()
            return

    def _build_history_tab(self):
        tab = self.tabs['history']
        self._history_entries = []
        self._history_cache = {}
        self._history_sizes = {}
        self._history_pending = None
        self._history_rows = {}
        self._history_query = tk.StringVar()
        self._history_checkpoints = tk.BooleanVar(value=False)
        self._history_message = tk.StringVar()
        controls = ttk.Frame(tab, style='Card.TFrame', padding=10)
        controls.pack(fill='x')
        ttk.Button(controls, text='Refresh', command=self._refresh_history).pack(side='left')
        open_saved = ttk.Button(controls, text='Open saved result…', command=self.open_result)
        open_saved.pack(side='left', padx=(6, 0))
        self.config_buttons.append(open_saved)
        self._history_load_button = ttk.Button(controls, text='Load', style='Primary.TButton',
                                               command=self._load_history_entry, state='disabled')
        self._history_load_button.pack(side='left', padx=6)
        self._history_compare_button = ttk.Button(controls, text='Compare A / B', style='Action.TButton',
                                                  command=self._compare_history, state='disabled')
        self._history_compare_button.pack(side='left', padx=(0,6))
        _WorkbenchTooltip(self._history_compare_button,
                          'Select two saved NPZ results with Ctrl+click. A is the upper row. Swap in the comparison window.')
        self._history_delete_button = ttk.Button(controls, text='Delete…', style='Stop.TButton',
                                                 command=self._delete_history_entry, state='disabled')
        self._history_delete_button.pack(side='left')
        ttk.Label(controls, text='Filter', style='Card.TLabel').pack(side='left', padx=(10, 4))
        ttk.Entry(controls, textvariable=self._history_query, width=16).pack(side='left', fill='x', expand=True)
        ttk.Checkbutton(controls, text='Show checkpoints', variable=self._history_checkpoints,
                        command=self._show_history_entries).pack(side='left', padx=10)
        self._history_geometry_button = ttk.Button(controls,text='FEM geometry…',style='Compact.TButton',
                                                    command=self._show_history_geometry)
        self._history_query.trace_add('write', lambda *_: self._show_history_entries())
        body = ttk.Frame(tab, style='Card.TFrame', padding=(10, 0, 10, 5))
        body.pack(fill='both', expand=True)
        columns = ('date', 'beamline', 'calculation', 'energy', 'settings', 'size', 'state')
        self._history_table = table = ttk.Treeview(body, columns=columns, show='headings', selectmode='extended')
        for column, title, size in zip(columns,
                ('Saved', 'RML', 'Calculation', 'Photon energy', 'Settings', 'Size', 'State'),
                (140, 220, 180, 125, 250, 95, 90)):
            table.heading(column, text=title)
            table.column(column, width=size, minwidth=65, stretch=column in ('beamline', 'settings'))
        table.column('size', anchor='e')
        scrollbar = ttk.Scrollbar(body, orient='vertical', command=table.yview)
        scrollbar.pack(side='right', fill='y')
        table.configure(yscrollcommand=scrollbar.set)
        table.pack(fill='both', expand=True)
        table.bind('<<TreeviewSelect>>', lambda _event: self._history_selection())
        table.bind('<Double-1>', lambda event: self._load_history_entry() if table.identify_row(event.y) else None)
        table.bind('<Return>', lambda _event: self._load_history_entry())
        detail = ttk.Label(tab, textvariable=self._history_message, style='Muted.TLabel', padding=(10, 4))
        detail.pack(fill='x')
        detail.bind('<Configure>', lambda event: detail.configure(wraplength=max(200, event.width - 22)))

    def _refresh_history(self):
        if not hasattr(self, '_history_table') or self._history_pending is not None:
            return
        folder = self.variables['output_dir'].get().strip()
        if not folder:
            self._history_entries = []
            self._history_sizes = {}
            self._show_history_entries()
            return
        self._history_message.set('Reading saved result metadata…')
        pending = self._history_pending = queue.Queue()
        cached = self._history_cache
        current_document = self._heat_document

        def read():
            try:
                entries, index = index_history(folder, cached,
                    thermal_openings=lambda meta:saved_thermal_openings(meta,_heat_controls))
                legacy_key = self._history_legacy_heatload_key(entries, entries, current_document)
                sizes = history_result_sizes(folder, entries, legacy_key)
                pending.put((entries, index, sizes))
            except (OSError, ValueError) as error:
                pending.put(error)

        threading.Thread(target=read, name='beamline-history', daemon=True).start()
        self.root.after(70, self._poll_history)

    def _poll_history(self):
        try:
            result = self._history_pending.get_nowait()
        except queue.Empty:
            self.root.after(70, self._poll_history)
            return
        self._history_pending = None
        if isinstance(result, Exception):
            self._history_message.set(str(result))
            return
        self._history_entries, self._history_cache, self._history_sizes = result
        self._show_history_entries()

    def _show_history_entries(self):
        table = self._history_table
        query = self._history_query.get().casefold().split()
        table.delete(*table.get_children())
        self._history_rows = {}
        for entry in self._history_entries:
            if entry.state == 'Checkpoint' and not self._history_checkpoints.get():
                continue
            timestamp = _gui_datetime.fromtimestamp(entry.modified).strftime('%Y-%m-%d %H:%M')
            size = format_history_size(self._history_sizes.get(entry.path, HistorySize(complete=False)))
            values = (timestamp, entry.beamline, entry.calculation, entry.energy, entry.settings, size, entry.state)
            searchable = ' '.join((*values, str(entry.path), entry.rml_path)).casefold()
            if all(word in searchable for word in query):
                row = table.insert('', 'end', values=values)
                self._history_rows[row] = entry
        self._history_selection()

    def _selected_history_entries(self):
        return [self._history_rows[row] for row in self._history_table.selection() if row in self._history_rows]

    def _compare_history(self):
        from .result_views import SavedComparison
        entries = self._selected_history_entries()
        if len(entries) == 2:
            SavedComparison(self, [entry.path for entry in entries])

    def _history_selection(self):
        entries = self._selected_history_entries()
        self._history_load_button.configure(state='normal' if len(entries) == 1 else 'disabled')
        comparable = len(entries)==2 and all(e.destination in ('2d','map','source','heatload','cooling')
                                              for e in entries)
        self._history_compare_button.configure(state='normal' if comparable else 'disabled')
        self._history_delete_button.configure(state='normal' if entries else 'disabled')
        geometry = entries[0].optic_geometry if len(entries)==1 else ()
        if geometry:
            count = len({entry.index for entry in geometry})
            self._history_geometry_button.configure(text=f'FEM geometry… ({count})')
            self._history_geometry_button.pack(side='right')
        else:
            self._history_geometry_button.pack_forget()
        if len(entries) > 1:
            self._history_message.set('Two results selected   ·   Compare A / B uses the upper row as A.' if comparable
                                      else f'{len(entries)} results selected   ·   Select two supported NPZ results for A / B.')
        elif not entries:
            self._history_message.set(f'{len(self._history_rows)} results · {self.variables["output_dir"].get()}   ·   Ctrl+click two rows to compare.')
        else:
            entry = entries[0]
            revision = f' · SHA-256 {entry.rml_sha256[:12]}…' if entry.rml_sha256 else ''
            geometry_note = ('FEM geometry was not recorded.'
                             if entry.destination in ('thermal','cooling') and not geometry else '')
            lines = (entry.settings, str(entry.path), f'{entry.rml_path or entry.beamline}{revision}',geometry_note)
            self._history_message.set('\n'.join(filter(None,lines)))

    def _show_history_geometry(self):
        entries = self._selected_history_entries()
        if len(entries)!=1 or not entries[0].optic_geometry:
            return
        entry = entries[0]
        popup=tk.Toplevel(self.root)
        popup.withdraw()
        popup.transient(self.root)
        popup.title('FEM geometry · '+entry.beamline)
        frame=ttk.Frame(popup,style='Card.TFrame',padding=12)
        frame.pack(fill='both',expand=True)
        caption = ' · '.join(filter(None,(entry.calculation,entry.energy)))
        ttk.Label(frame,text=caption,style='Section.TLabel').pack(anchor='w',pady=(0,8))
        body=ttk.Frame(frame,style='Card.TFrame')
        body.pack(fill='both',expand=True)
        columns = [('optic','Optic',170),('origin','Geometry from',140),('shape','Shape',78),
                   ('body','W × L × H [mm]',132),('tee','Web / flange [mm]',126)]
        if any(optic.energies for optic in entry.optic_geometry):
            columns.append(('energy','Energy',112))
        table=ttk.Treeview(body,columns=[key for key,_,_ in columns],show='headings',
                           height=min(10,len(entry.optic_geometry)),selectmode='browse')
        for key,label,width in columns:
            table.heading(key,text=label)
            table.column(key,width=_dialog_px(popup,width),minwidth=60,stretch=key=='optic')
        vertical=ttk.Scrollbar(body,orient='vertical',command=table.yview)
        horizontal=ttk.Scrollbar(body,orient='horizontal',command=table.xview)
        table.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
        body.columnconfigure(0,weight=1)
        body.rowconfigure(0,weight=1)
        table.grid(row=0,column=0,sticky='nsew')
        vertical.grid(row=0,column=1,sticky='ns')
        horizontal.grid(row=1,column=0,sticky='ew')
        names = {optic.name for optic in entry.optic_geometry
                 if any(other.name==optic.name and other.index!=optic.index for other in entry.optic_geometry)}
        for optic in entry.optic_geometry:
            name = f'{optic.name} ({optic.index+1})' if optic.name in names else optic.name
            origin = {'rml':'RML approximation','saved_profile':'Saved profile'}.get(optic.source,'Unrecorded')
            profile = optic.profile
            shape = ('T-profile' if profile.is_tee else 'Cuboid') if profile else '—'
            dimensions = (f'{profile.width_mm:g} × {profile.length_mm:g} × {profile.height_mm:g}'
                          if profile else '—')
            tee = f'{profile.web_width_mm:g} / {profile.flange_thickness_mm:g}' if profile and profile.is_tee else '—'
            table.insert('','end',values=(name,origin,shape,dimensions,tee,optic.energies))
        ttk.Button(frame,text='Close',command=popup.destroy).pack(anchor='e',pady=(8,0))
        popup.bind('<Escape>',lambda _event:popup.destroy())
        _show_workbench_anchored_dialog(popup,self._history_geometry_button)

    def _load_history_entry(self):
        if self.busy or self._cooling_running:
            self._history_message.set('Wait for the current calculation to finish before loading a result.')
            return
        entries = self._selected_history_entries()
        if len(entries) != 1:
            return
        entry = entries[0]
        try:
            if entry.destination == 'sideview':
                self._accept_sideview_trace(entry.path, loaded=True)
                self.right_tabs.select(self.tabs['sideview'])
            elif entry.destination == 'source':
                self._load_history_source(entry.path)
            elif entry.destination == 'heatload':
                self._load_history_heatload(entry)
            elif entry.destination == 'cooling':
                self._load_history_cooling(entry)
            else:
                if entry.destination in self.ENERGY_VIEWS:
                    self._select_energy_view(entry.destination)
                self.open_result(entry.path)
        except (OSError, ValueError, TypeError, KeyError) as error:
            messagebox.showerror('Open history result', str(error), parent=self.root)

    def _load_history_source(self, path):
        result = load_source_result(path)
        self._mark_source_archive(result, path)
        metadata = result['metadata']
        rml_loaded = self._restore_saved_result_rml(metadata,path)
        model = ('Compare' if result.get('model') == 'compare' else
                 'RayUI Gaussian' if 'phase' in result else 'Detailed (LW)')
        if self._source_job:
            self.root.after_cancel(self._source_job)
            self._source_job = None
        self._source_refreshing = True
        try:
            self._source_document = metadata['rml_document']
            self._source_result = result
            self.source_energy.set(str(metadata['energy_ev']))
            self.source_harmonic.set(str(metadata.get('harmonic') or 1))
            self.source_distance.set(str(metadata['distance_m']))
            self.source_model.set(model)
            self.source_view.set('2D comparison' if model == 'Compare' else '2D / 3D')
            if 'angle_orders' in self._source_result:
                self.source_view.set('Angular harmonics')
                ref = metadata.get('angle_comparison')
                self.angle_selection.set(f"H{ref['harmonic']}" if ref else 'Overview')
                self.angle_compare.set(bool(ref))
                self.angle_passed.set(False)
            self._sync_source_controls()
            self._sync_source_spectrum_range()
            self._populate_source_table()
            self._draw_source()
            self.source_status.set('Saved source result opened.' if rml_loaded else
                                   'Saved source result opened · matching RML unavailable.')
            self._history_source_opened = self.right_tabs.select() != str(self.tabs['source'])
            self.right_tabs.select(self.tabs['source'])
        finally:
            self._source_refreshing = False

    def _load_history_heatload(self, entry):
        result = load_heatload_result(entry.path, self._heat_document)
        if not self._restore_saved_result_rml(dict(result,rml_path=entry.rml_path),entry.path):
            raise ValueError(f'The matching RML revision is required to open {entry.beamline} power maps.')
        self._heat_result = result
        self._heat_result_path = str(entry.path)
        self._heat_caption.set(result['rml_name'] + '  ·  ' + _heat_caption(result))
        self._refresh_cooling_maps()
        self._heatload_element_changed()
        self._broadband_changed()
        self._heat_result_view.set('heatload')
        self.right_tabs.select(self.tabs['broadband' if result.get('broadband') else 'heatload'])
        self._show_heatload_view()
        self.status.set('Saved power maps opened')

    def _load_history_cooling(self, entry):
        metadata,results,errors = load_cooling_result(entry.path)
        if not self._restore_saved_result_rml(metadata,entry.path):
            raise ValueError(f'The matching RML revision is required to open {entry.beamline} Cooling FEM.')
        self._cooling_results,self._cooling_errors = results,errors
        self._cooling_result_path = str(entry.path)
        selected = next((name for name,optic in self._heat_elements.items()
                         if optic['index'] in results),None)
        if selected is not None:
            self._heat_values['element'].set(selected)
        suffix = f' · {len(errors)} unavailable' if errors else ''
        self._cooling_status.set(f"Saved Cooling FEM · {metadata['energy_eV']:g} eV · "
                                 f"coolant {metadata['coolant_c']:g} °C{suffix}")
        self._heat_result_view.set('cooling')
        self.right_tabs.select(self.tabs['heatload'])
        self._show_heatload_view()
        self._draw_cooling()
        self.status.set('Saved Cooling FEM opened')

    @staticmethod
    def _mark_source_archive(result, path):
        for snapshot in (result, result.get('detailed'), result.get('rayui')):
            if snapshot is not None:
                snapshot['metadata']['_archive_path'] = str(path)

    @staticmethod
    def _history_legacy_heatload_key(entries, reference_entries, current_document):
        heatload_revisions = {entry.rml_sha256 for entry in entries if entry.destination == 'heatload' and entry.rml_sha256}
        documents = {}
        archived_documents = {}

        def legacy_heatload_key(request):
            expected = request.get('rml_sha256')
            if expected not in heatload_revisions:
                return None
            rml = request['rml_path']
            document_key = rml, expected
            if document_key not in documents:
                current = current_document or {}
                try:
                    document = current if current.get('rml_sha256') == expected else inspect_rml(rml)
                except (OSError, ValueError, ET.ParseError):
                    document = {}
                if document.get('rml_sha256') != expected:
                    if expected not in archived_documents:
                        document = history_rml_document(reference_entries, expected)
                        if document is not None and 'pgm_controls' not in document:
                            document['pgm_controls'] = inspect_pgm_controls(document)
                        archived_documents[expected] = document
                    document = archived_documents[expected]
                documents[document_key] = document
            document = documents[document_key]
            return _heat_cache_key(document, _heat_configuration(document, request['options'])) if document else None

        return legacy_heatload_key

    def _delete_history_entry(self):
        if self.busy or self._cooling_running or self._history_pending is not None:
            self._history_message.set('Wait for the current calculation or History refresh to finish before deleting a result.')
            return
        entries = self._selected_history_entries()
        if not entries:
            return
        legacy_heatload_key = self._history_legacy_heatload_key(
            entries, self._history_entries, self._heat_document)
        try:
            plan = plan_history_deletions(self.variables['output_dir'].get(), entries, legacy_heatload_key)
            results = set(plan.results)
            listed = sorted(plan.targets, key=lambda path: path not in results)
            targets = '\n'.join(str(path.relative_to(plan.root)) for path in listed[:8])
            if len(listed) > 8:
                targets += f'\n…and {len(listed) - 8} more associated paths'
            entry = entries[0]
            description = (f'{entry.calculation} for {entry.beamline}' if len(results) == 1 else
                           f'{len(results)} selected calculations')
            size = measure_history_targets(plan.targets)
            estimate = f'Estimated space freed · {format_history_size(size)}'
            if not size.complete:
                estimate += ' (some files could not be measured)'
            confirmed = messagebox.askyesno(
                'Delete saved results',
                f'Permanently delete {description}?\n\n'
                f'{plan.root}\n{targets}\n\n'
                f'{estimate}\n'
                'All contents of the listed run folders will be deleted.',
                default='no', icon='warning', parent=self.root)
            if not confirmed:
                return
            if self.busy or self._cooling_running or self._history_worker_uses(plan):
                raise ValueError('A calculation is using these files. Wait for it to finish before deleting.')
            try:
                delete_history_result(plan)
            finally:
                self._forget_deleted_history_result(plan)
        except (OSError, ValueError) as error:
            messagebox.showerror('Delete saved results', str(error), parent=self.root)
            self._refresh_history()
            return
        self._refresh_history()
        self.status.set('Saved calculation deleted' if len(results) == 1 else f'{len(results)} saved calculations deleted')

    @staticmethod
    def _history_worker_uses(plan):
        if _execution_psutil is None:
            return False
        worker_options = {'--worker': 1, '--source-trace': 2, '--sideview-trace': 2, '--heatload': 2}
        for process in _execution_psutil.process_iter(['cmdline']):
            command = process.info['cmdline'] or ()
            for index, option in enumerate(command):
                if option in worker_options and any(plan.contains(path) for path in
                                                    command[index + 1:index + 1 + worker_options[option]]):
                    return True
        return False

    def _forget_deleted_history_result(self, plan):
        def deleted(path):
            return plan.contains(path) and not Path(path).exists()

        clear = []
        if deleted(self._displayed_scan_path):
            self.result = self._displayed_scan_path = None
            self._sync_statistics_scale_controls()
            self._sync_footprint_controls()
            self.scan_context.queue()
            self.result_caption.set('No scan result loaded')
            self._update_map_section_choices(None)
            self._statistics_table_dirty = True
            clear.extend(('2d', 'map', 'statistics'))
        if deleted(self._thermal_result_path):
            self._thermal_result = self._thermal_result_path = None
            clear.append('thermal_compare')
        if deleted(self._cooling_result_path):
            self._refresh_cooling_maps()
            clear.append('cooling')
        if deleted(self._heat_result_path):
            self._heat_result = self._heat_result_path = None
            self._heat_caption.set('No power maps loaded')
            self._refresh_cooling_maps()
            self._heatload_element_changed()
            self._broadband_changed()
            clear.extend(('heatload', 'cooling', 'broadband'))
        if deleted(getattr(self, '_sideview_archive_path', None)):
            self._sideview_trace_data = self._sideview_archive_path = None
            self._sideview_trace_finished = False
            self.sideview_trace_status.set('No trace loaded')
            self.sideview_beam_mode.set('Schematic')
            self._invalidate_sideview()
            clear.append('sideview')
        self._source_cache = {key: value for key, value in self._source_cache.items()
                              if not deleted(value['metadata'].get('_archive_path'))}
        if self._source_result and deleted(self._source_result['metadata'].get('_archive_path')):
            self._source_result = None
            self._populate_source_table()
            self.source_status.set('No source result loaded')
            clear.append('source')
        for key in clear:
            figure = self.plot_panels[key].make_figure()
            axis = figure.add_subplot()
            axis.set_axis_off()
            axis.text(.5, .5, 'Saved calculation deleted.', ha='center', va='center')
            self.plot_panels[key].replace(figure)
        self._sync_activity()

    def _restore_saved_result_rml(self, metadata, path):
        variable = self.variables['rml_path']
        current = self._raw_config().get('rml_path',variable.get()).strip()
        snapshots = self._settings_file.with_name('rml_revisions')
        matching = find_result_rml(metadata,path,current,BASE_DIR/'files',
                                   search_dirs=(self.variables['diode_dir'].get().strip(),),
                                   snapshot_directory=snapshots)
        if matching is None:
            self._event_log(f'Matching RML unavailable for {Path(path).name}. Select it in Settings → Files.')
            return False
        snapshot = metadata.get('rml_snapshot') or {}
        origin = snapshot.get('origin') if matching.is_relative_to(snapshots.resolve()) else None
        self._activate_beamline_rml(matching, archive_origin=origin, use_edits=False)
        document = self._scan_rml_document()
        return bool(document and Path(document['summary']['path']) == matching)

    def open_result(self,path=None,*,thermal=False):
        if self.busy:
            return
        if self._cooling_running:
            self.status.set('Wait for the FEM calculation to finish before opening saved data.')
            return
        if not path:
            recent = self._thermal_result_path if thermal else self._displayed_scan_path
            results_dir = Path(self.variables['output_dir'].get()).expanduser()
            initial_dir = next((folder for folder in
                                (Path(recent).parent if recent else results_dir, results_dir)
                                if folder.is_dir()), None)
            path = ask_open_file(parent=self.root,
                title='Open Heatload data' if thermal else 'Open a saved result',
                initialdir=str(initial_dir) if initial_dir is not None else None,
                filetypes=[('BEAMLINE result','*.npz'),('All files','*')])
        if not path:
            return
        try:
            opened=load_result(path)
            meta=opened['metadata']
            comparison=meta.get('thermal_comparison')
            if thermal and not comparison:
                raise ValueError('Select a saved Heatload comparison or transient scan.')
            rml_note='' if self._restore_saved_result_rml(meta,path) else ' · matching RML unavailable'
            if comparison:
                self._accept_thermal_result(opened,path)
                self._overview_index=-1
                sweep=opened['metadata'].get('transient_scan') or opened['metadata'].get('transient_preview')
                points = meta.get('thermal_points')
                first = points[0] if points else meta.get('experiment_point',{})
                bragg=bool(sweep['settings'].get('bragg')) if sweep else bool(first.get('bragg'))
                self._set_stage_plan(False,transient_stages(bragg) if sweep else _thermal_comparison_stages(bragg,bool(points)))
                if opened['metadata'].get('transient_preview'):
                    self._overview_stage(sweep['phase'])
                    self.status.set('Transient scan checkpoint opened'+rml_note)
                elif points and self._is_partial_result(opened):
                    self._overview_stage(_THERMAL_BATCH_STAGE)
                    self.status.set('Heatload comparison checkpoint opened'+rml_note)
                else:
                    self._paint_stages('finished')
                    self.status.set(('Transient scan opened' if sweep else 'Heatload comparison opened')+rml_note)
                return
            self._reset_live_previews(terminal=True)
            self._reset_plot_views()
            self._displayed_scan_path=str(path)
            self._accept_result(opened, saved=True)
            record=meta.get('scan_stages') or {}
            steps=record.get('steps')
            skipped=record.get('skipped',())
            if not steps and meta.get('engine'):
                steps=_point_scan_stages(meta['engine'])
                if 'Check point cache' in steps and 'internal_cache_hits' not in meta:
                    steps.remove('Check point cache')
                elif meta.get('internal_cache_misses')==0:
                    skipped=['Internal spectral trace']
            self._overview_index=-1
            plan=meta.get('work_plan') or {}
            adaptive=(not plan['full_grid_traced']) if 'full_grid_traced' in plan else bool(meta.get('survey_interpolated'))
            self._set_stage_plan(adaptive,steps)
            if not self._is_partial_result(opened):
                self._overview_skipped={i for i,name in enumerate(steps or ()) if name in skipped}
                self._paint_stages('finished')
            else:
                self.stage_counter.set('Saved partial scan')
            self._select_energy_view('map' if len(opened['c_values'])>1 and not _energy_only_result(opened) else '2d')
            self.status.set('Saved scan result opened'+rml_note)
        except Exception as exc:
            messagebox.showerror('Open result',str(exc),parent=self.root)

    def _update_result_captions(self,bundle,preview=False,preview_state=None):
        metadata = bundle.get('metadata') or {}
        config = metadata.get('config') or {}
        mode = metadata.get('mode',config.get('mode',''))
        optics = metadata.get('optics_mode',config.get('optics_mode',''))
        partial = self._is_partial_result(bundle)
        if metadata.get('engine'):
            model = metadata['engine']
            caption=f'{model} · {mode} / {optics} · 0.1% source band'
            sync = config.get('undulator_sync')
            if sync and 'undulator' in (metadata.get('beamline', {}).get('source') or {}).get('type', '').lower():
                caption += f' · Gap {sync}'
                if sync == CUSTOM:
                    caption += f" {float(config.get('undulator_offset_ev', 0.)):+g} eV"
            if _on_bragg_result(bundle):
                caption += ' · ML-PGM On Bragg'
            elif metadata.get('monochromator_type') == 'Fixed optics':
                caption += ' · Fixed RML optics'
            elif metadata.get('ml_scan'):
                caption += ' · ML-PGM at scan E/c'
            if model==_SCAN_INTERNAL:
                state=preview_state or metadata.get('preview_state') or ('live' if preview else 'partial')
                prefix=f'{state.upper()} · ' if partial else ''
                caption=f'{prefix}{caption}\n{_internal_point_count(bundle)}'
                self.dirty_caption.set('Completed internal points are marked. Unfinished cells are blank.' if partial
                                       else 'Displayed data uses the settings stored in this result.')
            self.result_caption.set(caption)
            if _on_bragg_result(bundle):
                self.section_caption.set('On Bragg uses a separate RCWA setting at each energy. '
                                         'See Bragg setting c(E) for the trajectory.')
            elif edge_refinement := metadata.get('edge_refinement'):
                target = edge_refinement.get('target')
                total = edge_refinement.get('total_added_points',edge_refinement['added_points'])
                caption = f'Absorption-edge refinement · {total:,} added energy points'
                self.section_caption.set(f'{caption} · latest {target}' if target else caption)
            else:
                if (metadata.get('ml_survey_focus') or {}).get('budget_limited'):
                    self.section_caption.set('Budgeted ML SURVEY · exact points at the selected c. Untraced points are blank.')
                else:
                    self.section_caption.set(('SURVEY model between trace points' if metadata.get('survey_interpolated') else 'Direct points')+' · photon-weighted histogram FWHM at the experiment.')
            return
        if _energy_only_result(bundle):
            self.result_caption.set(f"DCM · {mode} / {optics} · {len(bundle['energies'])} energies · "+('partial result' if partial else 'settings stored with result'))
            self.dirty_caption.set('DCM energy scan; unfinished energies are blank.' if partial else 'Displayed data uses the settings stored in this result.')
            self.section_caption.set('DCM: exact RAY energy points; adaptive ray counts when enabled. No c axis.')
            return
        if partial:
            state = preview_state or metadata.get('preview_state') or 'partial'
            if state=='live' and not preview:
                state = 'partial'
            prefix = 'LIVE / PARTIAL' if state=='live' else (state.upper()+' / PARTIAL' if state!='partial' else 'PARTIAL')
            count = metadata.get('completed_points',len(bundle.get('exact_values',[])))
            sequence = metadata.get('preview_sequence','—')
            provisional=metadata.get('preview_model')=='provisional-survey'
            self.result_caption.set(f'{prefix} · {mode} / {optics} · frame {sequence}\n{count} completed RAY points · '+
                                    (f'provisional model ({metadata.get("preview_model_points",count)} support)' if provisional else 'exact points only'))
            if provisional:
                self.dirty_caption.set('Provisional SURVEY estimates; validation pending. Exact points are marked.')
                self.section_caption.set(f'{prefix}: provisional SURVEY estimates; validation pending; exact points marked.')
            else:
                self.dirty_caption.set('Partial scan · performance maps contain completed RAY points; unfinished cells are blank.')
                self.section_caption.set(f'{prefix}: unfinished cells are blank. Moving c selects a row without running new traces.')
        else:
            self.result_caption.set(f"{mode} / {optics} · {len(bundle['energies'])} energies × {len(bundle['c_values'])} c · settings stored with result")
            self.dirty_caption.set('Displayed data uses the settings stored in this result.')
            if mode == 'SURVEY':
                interpolated = _survey_map_interpolated(bundle)
                if interpolated is False:
                    note = 'SURVEY: every available map cell was traced directly with RAY.'
                elif interpolated is True:
                    note = 'SURVEY: exact RAY support points and interpolated regions are marked.'
                else:
                    note = 'SURVEY: exact RAY support points are marked; interpolation status is unavailable.'
                self.section_caption.set(note+' Moving c does not run new traces.')
            else:
                self.section_caption.set('PRECISION: choose an exactly calculated c row without running new traces.')

    @staticmethod
    def _sideview_control_identity(bundle):
        controls = ((bundle or {}).get('metadata') or {}).get('effective_controls') or {}
        effective = controls.get('effective') or {}
        return (controls.get('grating_name'),controls.get('exit_slit_name'),
                effective.get('grating_line_density_l_mm'),effective.get('exit_slit_height_mm'))

    def _set_scan_waiting(self,waiting):
        if self.scan_waiting==waiting:return
        self.scan_waiting=waiting
        self._sync_plot_exports()
        for key,label in self.scan_wait_labels.items():
            panel=self.plot_panels[key].frame
            hidden,shown=(panel,label) if waiting else (label,panel)
            hidden.pack_forget()
            shown.pack(fill='both',expand=True)
        self._show_map_section_controls()

    def _accept_result(self,bundle,preview=False,preview_state=None,*,saved=False):
        self._set_scan_waiting(False)
        previous_bundle = getattr(self,'result',None)
        same_controls = self._sideview_control_identity(previous_bundle)==self._sideview_control_identity(bundle)
        previous_c = None
        if getattr(self,'result',None) is not None:
            try:
                previous_c = self._selected_c()
            except (AttributeError, TypeError, ValueError, IndexError):
                pass
        metadata = dict(bundle.get('metadata') or {})
        if preview:
            metadata.update(partial=True,preview=True,preview_state=preview_state or 'live')
        elif self._is_partial_result(bundle) and metadata.get('preview_state')=='live':
            metadata['preview_state'] = 'partial'
        bundle = dict(bundle,metadata=metadata)
        self.result = bundle
        if hasattr(self, 'scan_context'):
            self.scan_context.accept(saved)
        self._sync_statistics_scale_controls()
        self._sync_footprint_controls()
        self._sync_map_refinement()
        self._sync_edge_refinement()
        self._update_result_captions(bundle,preview=preview,preview_state=preview_state)
        c_values = np.asarray(bundle['c_values'],dtype=float)
        result_beamline=metadata.get('beamline')
        result_is_dcm=(metadata.get('monochromator_type')=='DCM' or
            (isinstance(result_beamline,dict) and inspect_pgm_controls(result_beamline).get('dcm_available',False)))
        on_bragg = _on_bragg_result(bundle)
        energy_only = result_is_dcm or _energy_only_result(bundle)
        self._update_map_section_choices(bundle if not energy_only and len(c_values)>1 else None)
        self.statistics_tabs.tab(self.statistics_map_tab,text='Energy curve' if energy_only else 'Map')
        if metadata.get('all_element_footprints') or self._footprint_only_result():
            self.scan_views['2d'].set(_FOOTPRINT_VIEW)
        elif saved and self.scan_views['2d'].get() == _FOOTPRINT_VIEW and (
                len(bundle['energies']) > 1 or not metadata.get('experiment_point')):
            self.scan_views['2d'].set(getattr(self, '_previous_curve', self.overview_label))
        for key,(choice,base_views) in self.scan_view_choices.items():
            if central_cone_profile(bundle) is None:
                base_views = tuple(v for v in base_views if self.scan_view_fields.get(v) != 'central_cone_flux')
            views = base_views
            if on_bragg:
                views = (*[view for view in base_views if self.scan_view_fields.get(view) not in DERIVED_MAP_FIELDS],
                         _BRAGG_CURVE_VIEW)
            elif key=='map' and self.map_section_keys:
                views = (*base_views,_TRANSMISSION_C_VIEW)
            if tuple(choice['values']) != views:
                choice.configure(values=views)
            if self.scan_views[key].get() not in views:
                self.scan_views[key].set(views[0] if len(views) == 1 else self.overview_label)
        self._set_metric_note()
        self._show_map_section_controls()
        if on_bragg:
            self._displayed_c.pack_forget()
        elif not self._displayed_c.winfo_manager():
            self._displayed_c.pack(side='left',before=self._displayed_c_value)
        self.c_slider.configure(state='normal' if len(c_values)>1 and not energy_only else 'disabled',
                                to=max(1,len(c_values)-1))
        reference = metadata.get('reference_c',metadata.get('reference_cff'))
        overlay=metadata.get('experiment_point') or {}
        if overlay.get('overlay') and overlay.get('cff') is not None:
            previous_c=overlay['cff']
        if previous_c is not None and math.isfinite(float(previous_c)) and float(previous_c)>1.:
            # If an experiment-point c lies between configured map rows,
            # initialize to its nearest neighbor instead of falling back to
            # the first row (often c=1.5).
            reference = previous_c
        try:
            reference = float(reference)
        except (TypeError,ValueError,OverflowError):
            reference = math.nan
        index = int(np.argmin(abs(c_values-reference))) if len(c_values) and math.isfinite(reference) else 0
        self.c_index.set(index)
        self.c_label.set('On Bragg' if on_bragg else 'c: n/a (DCM)' if result_is_dcm
                         else 'Fixed optics' if energy_only
                         else f'c = {c_values[index]:g}' if len(c_values) else '—')
        rml = metadata.get('beamline')
        same_rml = False
        if isinstance(rml,dict):
            previous_rml = getattr(self,'rml_document',None)
            same_rml = (isinstance(previous_rml,dict) and bool(rml.get('rml_sha256')) and
                        rml.get('rml_sha256')==previous_rml.get('rml_sha256'))
            self.rml_document = rml
            if hasattr(self,'sideview_source') and self._scan_rml_document() is None:
                self.sideview_source.set('Displayed result RML')
            caption = ('Original RML values for this partial scan · read-only' if self._is_partial_result(bundle)
                       else 'Original RML values stored in this result · read-only')
            controls = metadata.get('effective_controls') or {}
            effective = controls.get('effective') or {}
            applied = []
            density = _workbench_finite(effective.get('grating_line_density_l_mm'))
            height = _workbench_finite(effective.get('exit_slit_height_mm'))
            if math.isfinite(density):
                applied.append(f'{controls.get("grating_name") or "Grating"}: {density:g} lines/mm')
            if math.isfinite(height):
                applied.append(f'{controls.get("exit_slit_name") or "Exit slit"}: h={height:g} mm')
            if applied:
                caption += ' · scan used ' + '; '.join(applied)
            self.rml_caption.set(caption)
            if not preview or not same_rml:
                self._populate_rml()
        self._sync_plot_exports()
        self._statistics_table_dirty=True
        if hasattr(self,'statistics_caption'):
            self.statistics_caption.set('Directly calculated points · final complete pass.\n'
                'Flux uncertainty requires a verified statistical basis; the count proxy is diagnostic only.')
        self.dirty = {key:(self.dirty[key] if preview and same_rml and same_controls and key=='sideview' else True)
                      for key in self.dirty}
        if self._footprint_only_result() and self._energy_result_view.get() == 'map':
            self._energy_result_view.set('2d')
            self._show_energy_view()
        self._render_current()

    def _footprint_only_result(self):
        return (self.result or {}).get('metadata', {}).get('footprint_element') is not None

    def _selected_c(self):
        if self.result is None:
            return None
        values = np.asarray(self.result['c_values'],dtype=float)
        index = max(0,min(len(values)-1,int(round(self.c_index.get()))))
        return float(values[index])

    def _slider_changed(self,_value=None):
        if self.result is None:
            return
        c_value = self._selected_c()
        self.c_label.set('On Bragg' if _on_bragg_result(self.result) else
                         'Fixed optics' if self.result['metadata'].get('monochromator_type') == 'Fixed optics' else
                         'c: n/a (DCM)' if _energy_only_result(self.result) else f'c = {c_value:g}')
        self.dirty['2d'] = True
        if self.scan_views['map'].get()==self.overview_label:
            self.dirty['map'] = True
        if self._slider_job:
            self.root.after_cancel(self._slider_job)
        self._slider_job = self.root.after(90,self._slider_draw)

    def _slider_draw(self):
        self._slider_job = None
        self._render_current()

    def _set_metric_note(self):
        if not self.result:
            return
        meta = self.result.get('metadata') or {}
        if meta.get('engine') != _SCAN_INTERNAL or _on_bragg_result(self.result) or meta.get('edge_refinement'):
            return
        field = self.scan_view_fields.get(self.scan_views['2d'].get())
        default = ('SURVEY estimates between points' if meta.get('survey_interpolated') else 'Direct points')
        if (meta.get('ml_survey_focus') or {}).get('budget_limited'):
            default = 'Budgeted ML SURVEY · exact points at the selected c. Untraced points are blank.'
        text = {
            'spot_hor_um':'Photon-weighted histogram FWHM · connected peak at the experiment.',
            'spot_ver_um':'Photon-weighted histogram FWHM · connected peak at the experiment.',
            'resolving_power':'E/ΔE · ΔE is the photon-weighted spectral FWHM at the experiment.',
            'beamline_flux':'Photons per second reaching the experiment within the simulated input band.',
            'central_cone_flux':'LW reference at on-axis resonance · harmonic selection before AU1 · 0.1% BW.',
            'source_flux':'Launched before AU1 · denominator of beamline transmission.',
            'axuv_current_A':'AXUV · sample flux converted to A at the nominal photon energy. More → Diode calculator.',
            'gaasp_current_A':'GaAsP · sample flux converted to A at the nominal photon energy. More → Diode calculator.',
        }.get(field, '')
        if self.scan_views['2d'].get() == _FOOTPRINT_VIEW:
            text = 'Local coordinates · use the element and stage selectors to inspect this trace.'
        self.section_caption.set(default + (' · ' + text if text else ''))

    def _scan_view_changed(self,key):
        if key == '2d':
            self._set_metric_note()
        if key=='map':
            self._show_map_section_controls()
            self._sync_map_refinement()
        self.dirty[key]=True
        self._render_current()

    def _update_map_section_choices(self,bundle):
        self.map_section_samples = _traced_transmission_sections(bundle) if bundle is not None else {}
        self.map_section_keys = {}
        for energy,harmonic in self.map_section_samples:
            label = np.format_float_positional(energy,trim='-')
            if harmonic>0:
                label += f' · H{harmonic}'
            self.map_section_keys[label] = (energy,harmonic)
        if tuple(self.map_section_choice['values'])!=tuple(self.map_section_keys):
            self.map_section_choice.configure(values=tuple(self.map_section_keys))
        if self.map_section_energy.get() not in self.map_section_keys:
            self.map_section_energy.set(next(iter(self.map_section_keys),''))

    def _show_map_section_controls(self):
        if (not self.scan_waiting and self.scan_views['map'].get()==_TRANSMISSION_C_VIEW
                and self.map_section_keys):
            if not self.map_section_row.winfo_manager():
                self.map_section_row.pack(fill='x',before=self.plot_panels['map'].frame)
        else:
            self.map_section_row.pack_forget()

    def _plot_options_changed(self):
        self._reset_plot_views()
        self.dirty = {key: True for key in self.dirty}
        self._render_current()

    def _reset_plot_views(self):
        for key,panel in getattr(self,'plot_panels',{}).items():
            if key in ('2d','map','statistics') and hasattr(panel,'reset_view'):
                panel.reset_view()

    def _performance_resized(self,key,event):
        size=(int(event.width),int(event.height))
        sizes=getattr(self,'_performance_panel_sizes',{})
        if min(size)<100 or sizes.get(key)==size:
            return
        self._performance_panel_sizes=sizes
        sizes[key]=size
        self.dirty[key]=True
        if self._active_plot_view()!=key:
            return
        jobs=getattr(self,'_performance_resize_jobs',{})
        self._performance_resize_jobs=jobs
        if jobs.get(key):self.root.after_cancel(jobs[key])
        jobs[key]=self.root.after(200,lambda:self._redraw_resized_performance(key))

    def _redraw_resized_performance(self,key):
        getattr(self,'_performance_resize_jobs',{}).pop(key,None)
        if getattr(self,'closing',False) or getattr(self,'_closed',False):
            return
        if self._active_plot_view()==key:
            self._render_current()

    def _cancel_performance_resizes(self):
        for token in getattr(self,'_performance_resize_jobs',{}).values():
            try:self.root.after_cancel(token)
            except Exception:pass
        self._performance_resize_jobs={}

    def _retry_plot_draw(self):
        self._plot_retry_job=None
        self._render_current()

    def _tab_changed(self):
        _WorkbenchTooltip.dismiss_active()
        self._sync_stage_visibility()
        selected = self.right_tabs.select()
        if selected != str(self.tabs['source']) and getattr(self, '_gap_exit_job', None):
            self._cancel_gap_exit_flux()
            self.dirty['source'] = True
        dialog = getattr(self,'_bb_settings_dialog',None)
        if dialog is not None and selected != str(self.tabs['broadband']) and dialog.state() != 'withdrawn':
            dialog.withdraw()
        self._sync_workspace_nav()
        if selected == str(self.tabs['sideview']):
            self._prepare_sideview()
        if selected == str(self.tabs['monodesign']):
            self._select_mono_design(self._mono_design_view)
        if selected == str(self.tabs['misalignment']):
            self._misalignment_tab.refresh()
        if selected == str(self.tabs['source']) and getattr(self, '_history_source_opened', False):
            self._history_source_opened = False
        elif hasattr(self,'source_auto') and not self._source_refreshing:
            self._schedule_source_trace()
        if selected == str(self.tabs['history']):
            self._refresh_history()
        if hasattr(self,'resource_pane') and self.right_tabs.select()==str(self.tabs['cpu']):
            self.resource_pane.render()
        self._render_current()

    def _active_plot_view(self):
        selected = self.right_tabs.select()
        key = next((key for key,tab in self.tabs.items() if str(tab)==selected),None)
        if key=='energy':
            return self._energy_result_view.get()
        if key=='heatload' and hasattr(self,'_heat_result_view'):
            return self._heat_result_view.get()
        return key

    def _render_current(self):
        if not hasattr(self,'right_tabs'):
            return
        key = self._active_plot_view()
        if key=='statistics' and hasattr(self,'statistics_tabs') and self.statistics_tabs.select()==str(self.statistics_points_tab):
            self._refresh_statistics_table()
            return
        if key not in self.plot_panels or not self.dirty.get(key):
            return
        if key=='sideview':
            self._render_sideview()
            return
        if key=='source':
            self._render_source()
            return
        if key=='broadband':
            self._render_broadband()
            return
        if key=='heatload':
            self._render_heatload()
            return
        if key=='cooling':
            self._render_cooling()
            return
        if key=='thermal_compare':
            bundle = self._thermal_result
            panel = self.plot_panels[key]
            if bundle is None:
                waiting = bool(self.busy and self._running_thermal)
                message = ('Waiting for the first result from this run…' if waiting else
                           'Select optics and compare the focus, spectrum and flux with and without deformation.')
                if panel.placeholder is not None:
                    panel.placeholder.configure(text=message)
                    self.dirty[key] = False
                    return

                def draw(figure,_):
                    figure.clear()
                    figure.set_layout_engine(None)
                    figure.text(.5,.5,message,ha='center',va='center',color=paint.MUTED)
                    return figure
                identity = ('thermal-placeholder',waiting)
            else:
                view = self._thermal_view.get()
                metadata = bundle['metadata']
                sweep = metadata.get('transient_scan')
                live = metadata.get('transient_preview')
                points = metadata.get('thermal_points')
                detail = self._thermal_detail.get() if points else ''
                point = self._thermal_detail_points.get(detail, points[0] if points else metadata.get('experiment_point'))
                openings = saved_thermal_openings(metadata,_heat_controls)
                extent = None
                if points and self._is_partial_result(bundle):
                    state = metadata.get('preview_state','partial').capitalize()
                    progress = f"{state} · {metadata['completed_points']}/{metadata['total_points']} energies"
                    openings = ' · '.join(filter(None,(progress,openings)))
                    extent = (bundle['energies'][0],bundle['energies'][-1])
                if live:
                    def draw(figure,_):
                        return create_transient_preview_figure(live,view,figure=figure,openings=openings)
                elif sweep:
                    def draw(figure,_):
                        return create_transient_figure(sweep,view,figure=figure,openings=openings)
                elif points and view in COMPARISON_VIEWS:
                    def draw(figure,_):
                        return comparison_figure(points,view,figure=figure,openings=openings,extent=extent)
                elif view==BRAGG_LOAD_VIEW:
                    def draw(figure,_):
                        return create_bragg_point_figure(point['bragg'],figure=figure,openings=openings)
                else:
                    shown = dict(bundle,metadata=dict(bundle['metadata'],experiment_point=point)) if points else bundle
                    def draw(figure,_):
                        return _experiment_figure(shown,figure=figure,weighted=view==_WEIGHTED_FOOTPRINT_VIEW,
                                                  openings=openings or None)
                identity = (id(bundle),view,detail)
            rendered = panel.redraw(draw,identity)
            self.dirty[key] = not rendered
            if not rendered and not getattr(self,'_plot_retry_job',None):
                self._plot_retry_job=self.root.after(160,self._retry_plot_draw)
            return
        if self.result is None or (key in self.scan_views and self.scan_waiting):
            return
        try:
            panel=self.plot_panels[key]
            if key in self.ENERGY_VIEWS and self._footprint_only_result() and not self._footprint_active():
                # Legacy single-optic files have no spectrum. Keep the scan setup
                # accessible without presenting a footprint as an energy map.
                def setup_only(figure, _):
                    figure.clear()
                    figure.set_layout_engine(None)
                    figure.text(.5, .5, 'This file contains only a footprint.\nRun or open a scan to display a spectrum.',
                                ha='center', va='center', color=paint.MUTED)
                    return figure
                self.dirty[key] = not panel.redraw(setup_only, ('footprint-only', key))
                return
            if key=='2d' and self.scan_views[key].get()==_FOOTPRINT_VIEW:
                point=self.result.get('metadata',{}).get('experiment_point') or {}
                from .footprint_plot import stage_data, peak_density
                element = self._point_elements.get(self.point_element.get()) if key == '2d' else None
                stage = self._footprint_stage.get().lower() if key == '2d' else None
                data = stage_data(point, element, stage)
                if not self._footprint_hold.get() or not self._footprint_limit:
                    self._footprint_limit = peak_density(data)
                options = dict(stream=stage, view=self._footprint_view.get(), equal=self._footprint_equal.get(),
                               full=self._footprint_full.get(), colour=self._footprint_colour.get(),
                               limit=self._footprint_limit)
                identity = ('experiment-footprint', id(point), element, stage, options['view'],
                            options['equal'], options['full'])
                if not panel.redraw(lambda figure,state:_experiment_figure(
                        self.result,figure=figure,element=element,**options),identity):
                    if not getattr(self,'_plot_retry_job',None):
                        self._plot_retry_job=self.root.after(160,self._retry_plot_draw)
                    return
                self.dirty[key]=False
                return
            plot_kind=key
            c_section=None
            if key=='statistics':
                metric=self.statistics_metric.get()
            elif self.scan_views[key].get()==_BRAGG_CURVE_VIEW:
                metric=None
                plot_kind='bragg'
            elif key=='map' and self.scan_views[key].get()==_TRANSMISSION_C_VIEW:
                metric='transmission_percent'
                plot_kind='c_section'
                c_section=self.map_section_keys.get(self.map_section_energy.get())
            else:
                metric=self.scan_view_fields[self.scan_views[key].get()]
                if key=='2d' and metric is not None:plot_kind='curve'
                if key=='map' and metric is None:plot_kind='dashboard'
            scales=self._axis_scale_options()

            def draw(figure=None,state=None):
                options=dict(figure=figure,live_scale_state=state,**scales)
                if key=='statistics':
                    return create_statistics_figure(self.result,metric=metric,**options)
                rendered = create_plot_figure(self.result,kind=plot_kind,metric=metric,
                                              c_value=self._selected_c(),shared_spots=self.shared_spot_scale.get(),
                                              show_trace_points=self.show_trace_points.get(),c_section=c_section,
                                              c_samples=self.map_section_samples.get(c_section) if c_section else None,**options)
                if (plot_kind == 'curve' and figure is not None and figure.get_figheight() < 4.5
                        and not self._is_partial_result(self.result) and not _on_bragg_result(self.result)):
                    # The complete provenance is available in Details. Retain the
                    # beamline and optical configuration on short embedded plots.
                    heading = getattr(rendered, '_suptitle', None)
                    if heading is not None:
                        rows = heading.get_text().splitlines()
                        if len(rows) >= 3:
                            filename = rows[1].split('|')[0].strip()
                            heading.set_text(filename + ' · ' + rows[0] + '\n' + rows[-1])
                edges = self._visible_energy_edges()
                if edges:
                    show_edge_guides(rendered,edges)
                return rendered

            if hasattr(panel,'redraw'):
                energies=np.asarray(self.result['energies'],dtype=float)
                c_values=np.asarray(self.result['c_values'],dtype=float)
                identity=(plot_kind,metric,scales['x_scale'],scales['y_scale'],scales['scale'],
                          self.shared_spot_scale.get() if key in self.scan_views else False,
                          self.show_trace_points.get() if key in self.scan_views else True,
                          energies.tobytes(),c_values.tobytes(),_on_bragg_result(self.result),c_section)
                if not panel.redraw(draw,identity):
                    if not getattr(self,'_plot_retry_job',None):
                        self._plot_retry_job=self.root.after(160,self._retry_plot_draw)
                    return
            else:
                panel.replace(draw())
            self.dirty[key] = False
        except Exception as exc:
            self._append_log('Plot: '+str(exc))
            self.status.set('Could not display the plot · see Run log')

    def _ask_ascii_export(self,title,initialfile):
        labels = {'ASCII, tab-separated (decimal comma)':'ascii-excel',
                  'ASCII, tab-separated (decimal point)':'ascii-origin'}
        last = getattr(self,'_ascii_export_label',next(iter(labels)))
        selected = tk.StringVar(master=self.root,value=last)
        path = ask_save_file(parent=self.root,title=title,initialfile=Path(initialfile).with_suffix('.txt').name,
            defaultextension='.txt',filetypes=[(label,'*.txt') for label in labels],typevariable=selected,
            strict_filetypes=True)
        if path and Path(path).suffix.lower()!='.txt':
            messagebox.showerror('Export ASCII','Choose a file name ending in .txt.',parent=self.root)
            return '',labels[last]
        label = selected.get()
        if path and label in labels:
            self._ascii_export_label=label
        return path,labels.get(label,labels[last])

    def _export_current_plot_data(self,key,initialfile):
        self._render_current()
        figure = self.plot_panels[key].figure
        if figure is None or self.dirty.get(key):
            messagebox.showinfo('Export ASCII','Display a calculated plot first.',parent=self.root)
            return
        path,profile = self._ask_ascii_export('Export current plot',initialfile)
        if not path:
            return
        try:
            if key=='source' and self.source_view.get() == 'Harmonic contributions':
                md = self._source_result['metadata']
                data = md.get('harmonic_contributions')
                if not data:
                    raise ValueError(md.get('harmonic_note','Calculate the source first.'))
                with csv_table(path, ['Energy [eV]', 'Tuned harmonic', 'K', 'Nearest order',
                                      'Transmitted [ph/s]', 'Share [%]'], profile=profile) as write_row:
                    for h, amount in data['orders']:
                        write_row([data['energy_ev'], data['harmonic'], data['k'], h, amount,
                                   100 * amount/data['accepted_ph_s']])
            else:
                export_plot_csv(figure,path,profile=profile)
            self.status.set('ASCII exported: '+Path(path).name)
        except Exception as exc:
            messagebox.showerror('Export ASCII',str(exc),parent=self.root)

    def export_exact_data(self):
        from .workbench_engine import export_result_csv
        if self.result is None:
            messagebox.showinfo('Export ASCII','Run a scan or open a saved result first.',parent=self.root)
            return
        path, profile = self._ask_ascii_export('Export exact scan points', 'scan_exact.txt')
        if path:
            try:
                export_result_csv(self.result, path, profile=profile, exact_only=True)
            except (OSError, ValueError, KeyError) as error:
                messagebox.showerror('Export ASCII', str(error), parent=self.root)

    def export_data(self,*,thermal=False,plot=False):
        result = self._thermal_result if thermal else self.result
        if result is None:
            messagebox.showinfo('Export ASCII','Run a scan or open a saved result first.',parent=self.root)
            return
        if thermal:
            key = 'thermal_compare'
            view = self._thermal_view.get()
        else:
            key = self._energy_result_view.get()
            view = self.scan_views[key].get()
        filename = view.lower()
        if plot:
            filename += '_plot_interpolated'
        if view==_TRANSMISSION_C_VIEW:
            section = self.map_section_keys.get(self.map_section_energy.get())
            if section:
                energy, harmonic = section
                filename += f'_{energy:g}eV'
                if harmonic>0:
                    filename += f'_H{harmonic}'
        self._export_current_plot_data(key,f'{_safe_stem(filename)}.txt')

    def export_figure(self,key):
        if key=='thermal_compare' and self._thermal_result is None:
            return
        if self.result is None and key not in ('sideview','source','thermal_compare'):
            return
        if key in self.scan_views and self.scan_waiting:
            self.status.set(self.scan_wait_text.get())
            return
        self._render_current()
        panel = self.plot_panels[key]
        if panel.figure is None:
            return
        schematic=getattr(self,'_sideview_schematic_export',None) if key=='sideview' else None
        filename=f'beamline_{key}.png'
        if schematic:
            filename=Path(schematic['layout']['summary']['filename']).stem+'_schematic.png'
        path = ask_save_file(parent=self.root,title='Export figure',
            defaultextension='.png',filetypes=[('PNG','*.png'),('PDF','*.pdf'),('SVG','*.svg')],
            initialfile=filename)
        if path:
            try:
                if schematic:
                    from matplotlib import rc_context
                    with rc_context({'svg.fonttype':'none','pdf.fonttype':42}):
                        build_schematic_figure(**schematic).savefig(path,dpi=300,facecolor=paint.PANEL)
                    self.status.set('Figure exported: '+Path(path).name)
                    return
                if key=='source' and self._source_result is not None and self.source_view.get() not in ('Gap tuning','Angular harmonics'):
                    model=self.source_model.get();distance=float(self.source_distance.get());view=self.source_view.get()
                    if model=='Compare':
                        figure=create_source_comparison_figure(self._source_result,distance_m=distance,view=view,
                            scale=self.source_scale.get(),aspect='equal' if self.source_equal_axes.get() else 'auto')
                    else:
                        figure=create_source_figure(self._source_result,distance_m=distance,scale=self.source_scale.get(),
                            aspect='equal' if self.source_equal_axes.get() else 'auto',quantity=self.source_quantity.get(),
                            include_table=model=='Detailed (LW)',view=view,spectrum_range=self.source_spectrum_range.get(),
                            show_kim=self.source_show_kim.get())
                else:figure=panel.figure
                figure.savefig(path,dpi=180,bbox_inches='tight',facecolor=paint.PANEL)
                self.status.set('Figure exported: '+Path(path).name)
            except Exception as exc:
                messagebox.showerror('Export figure',str(exc),parent=self.root)

    def close(self):
        self._misalignment_tab.cancel.set()
        self._cancel_gap_exit_flux()
        if getattr(self,'_ai_queue',None) is not None:self._close_ai()
        for name in ('_source_job','_source_plot_job'):
            if getattr(self,name,None):self.root.after_cancel(getattr(self,name));setattr(self,name,None)
        _WorkbenchTooltip.dismiss_active()
        self._persist_settings()
        if self.closing:
            return
        if self.busy:
            # Closing the workbench also cancels its own worker; never leave orphan RAY jobs.
            self.closing = True
            self.cancel_calculation()
            self.status.set('The workbench will close after the calculation stops…')
        else:
            self._close_sideview_session()
            if self._mono_design is not None:
                self._mono_design.close(confirm=False)
            self._closed=True
            self._cancel_performance_resizes()
            if self._poll_id:
                self.root.after_cancel(self._poll_id)
            if self._settings_job:
                self.root.after_cancel(self._settings_job)
            if getattr(self,'_sideview_job',None):
                self.root.after_cancel(self._sideview_job)
            if getattr(self,'_plot_retry_job',None):
                self.root.after_cancel(self._plot_retry_job)
            self._monitor.stop()
            self.root.destroy()


def _set_windows_dpi_awareness():
    """Ask Windows for per-monitor DPI before creating the Tk root window."""
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        # PER_MONITOR_AWARE_V2; this can fail harmlessly when a host such as
        # Spyder has already selected a process DPI-awareness context.
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError, ValueError):
        pass
    try:
        import ctypes
        # Windows 8.1 fallback. ERROR_ACCESS_DENIED means awareness was
        # already set by the host, so the window DPI query below still wins.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError, ValueError):
        pass


def _windows_window_dpi(root):
    """Read the effective DPI of the window, including a host's DPI context."""
    if sys.platform != 'win32':
        return None
    try:
        import ctypes
        user32=ctypes.windll.user32
        hwnd=ctypes.c_void_p(root.winfo_id())
        user32.GetAncestor.argtypes=(ctypes.c_void_p,ctypes.c_uint)
        user32.GetAncestor.restype=ctypes.c_void_p
        hwnd=ctypes.c_void_p(user32.GetAncestor(hwnd,2) or hwnd.value)
        get_window_dpi=getattr(user32,'GetDpiForWindow',None)
        dpi=int(get_window_dpi(hwnd)) if get_window_dpi is not None else 0
        if dpi<=0:
            get_system_dpi=getattr(user32,'GetDpiForSystem',None)
            dpi=int(get_system_dpi()) if get_system_dpi is not None else 0
        if dpi<=0:
            dpi=int(round(float(root.winfo_fpixels('1i'))))
        return max(72,min(384,dpi))
    except (AttributeError,OSError,ValueError,TypeError):
        return None


def _apply_tk_window_dpi(root):
    dpi = _windows_window_dpi(root)
    if dpi is not None:
        root.tk.call('tk','scaling',dpi/72.0)
    return dpi


def _follow_windows_dpi(app, initial_dpi):
    if initial_dpi is None:
        return
    from beamline_core.ui_scaling import TkMonitorScaling, WindowsWindowIcons

    root = app.root
    scaling = TkMonitorScaling(root)
    icon_path = Path(__file__).with_name('assets') / 'workbench.ico'
    icons = WindowsWindowIcons(root, icon_path) if icon_path.is_file() else None
    if icons is not None:
        icons.apply(initial_dpi)
    dpi = initial_dpi
    job = None

    def check():
        nonlocal dpi, job
        current_dpi = _windows_window_dpi(root)
        if current_dpi is not None and current_dpi != dpi:
            _WorkbenchTooltip.dismiss_active()
            scaling.apply(current_dpi)
            if icons is not None:
                icons.apply(current_dpi)
            app._scale_control_styles(current_dpi)
            root.after_idle(app._layout_home_tiles)
            app._home_schematic._update_device_pixel_ratio()
            app._queue_home_schematic()
            # TkAgg normally refreshes its device pixel ratio only on Map.
            for panel in app.plot_panels.values():
                if panel.canvas is not None:
                    panel.canvas._update_device_pixel_ratio()
                    panel.toolbar._rescale()
                    panel._queue_canvas_size()
            app.resource_pane.canvas._update_device_pixel_ratio()
            if app._mono_design is not None:
                app._mono_design.refresh_display_dpi()
            if app.right_tabs.select() == str(app.tabs['rml']) and app._beamline_view.get() == 'schematic':
                app._draw_beamline_schematic()
            dpi = current_dpi
        job = root.after(200, check)

    def stop(event):
        if event.widget is root:
            if job is not None:
                root.after_cancel(job)
            if icons is not None:
                icons.close()

    job = root.after(200, check)
    root.bind('<Destroy>', stop, add='+')


def launch_gui(initial_config=None,result_path=None):
    """Start the desktop app; the computational module remains headless importable."""
    _set_windows_dpi_awareness()
    if sys.platform == 'win32' and not getattr(sys,'frozen',False):
        import ctypes

        # A script has no Workbench executable resource for the taskbar to use.
        set_app_id = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        set_app_id.argtypes = [ctypes.c_wchar_p]
        set_app_id.restype = ctypes.c_long
        set_app_id('BEAMLINE.Workbench.Script')
    try:
        import tkinter as _tk
    except ImportError as exc:
        raise RuntimeError('Tkinter is missing. Install Python with Tcl/Tk support.') from exc
    root = _tk.Tk()
    if sys.platform == 'win32':
        root.withdraw()
    dpi = _apply_tk_window_dpi(root)
    app = BeamlineWorkbench(root,initial_config=initial_config,result_path=result_path)
    _follow_windows_dpi(app,dpi)
    if sys.platform == 'win32':
        root.deiconify()
    root.mainloop()
    return app

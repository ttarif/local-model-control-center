#!/usr/bin/env -S gjs -m

import Adw from 'gi://Adw?version=1';
import Gdk from 'gi://Gdk?version=4.0';
import Gio from 'gi://Gio?version=2.0';
import GLib from 'gi://GLib?version=2.0';
import GObject from 'gi://GObject?version=2.0';
import Gtk from 'gi://Gtk?version=4.0';
import Soup from 'gi://Soup?version=3.0';

Gio._promisify(
    Gio.Subprocess.prototype,
    'communicate_utf8_async',
    'communicate_utf8_finish',
);
Gio._promisify(
    Soup.Session.prototype,
    'send_and_read_async',
    'send_and_read_finish',
);

const APP_ID = 'io.omarchy.LocalModelControl';
const SERVICE = 'local-model-server.service';
const HEALTH_URL = 'http://127.0.0.1:8011/health';
const STATS_URL = 'http://127.0.0.1:8011/stats';
const HOME = GLib.get_home_dir();
const MODELS_ROOT = GLib.build_filenamev([HOME, 'models']);
const MODEL_EXPORT_MARKERS = Object.freeze([
    'config.json',
    'openvino_config.json',
    'preprocessor_config.json',
    'generation_config.json',
    'tokenizer_config.json',
    'tokenizer.json',
    'chat_template.jinja',
    'openvino_language_model.xml',
    'openvino_language_model.bin',
    'openvino_text_embeddings_model.xml',
    'openvino_text_embeddings_model.bin',
    'openvino_vision_embeddings_model.xml',
    'openvino_vision_embeddings_model.bin',
    'openvino_tokenizer.xml',
    'openvino_tokenizer.bin',
    'openvino_detokenizer.xml',
    'openvino_detokenizer.bin',
]);
const QWEN35_MODEL_MARKERS = Object.freeze([
    'openvino_vision_embeddings_pos_model.xml',
    'openvino_vision_embeddings_pos_model.bin',
    'openvino_vision_embeddings_merger_model.xml',
    'openvino_vision_embeddings_merger_model.bin',
]);
const LLM_MODEL_MARKERS = Object.freeze([
    'config.json',
    'openvino_config.json',
    'generation_config.json',
    'tokenizer_config.json',
    'tokenizer.json',
    'openvino_model.xml',
    'openvino_model.bin',
    'openvino_tokenizer.xml',
    'openvino_tokenizer.bin',
    'openvino_detokenizer.xml',
    'openvino_detokenizer.bin',
]);
const PROJECT_ROOT = GLib.build_filenamev([HOME, 'Projects', 'local-model-control-center']);
const SCHEMA_PATH = GLib.build_filenamev([PROJECT_ROOT, 'config', 'settings-schema.json']);
const SETTINGS_PATH = GLib.build_filenamev([HOME, '.config', 'local-model-control', 'settings.json']);
const CSS_PATH = GLib.build_filenamev([PROJECT_ROOT, 'assets', 'style.css']);
const REFRESH_SECONDS = 2;

const SPACE = Object.freeze({
    xs: 4,
    sm: 8,
    md: 16,
    lg: 24,
    xl: 32,
});

const GROUPS = Object.freeze([
    {
        title: 'Model',
        description: 'Select the OpenVINO export and the API identity exposed to clients.',
        fields: ['model_name', 'model_dir', 'profile'],
    },
    {
        title: 'Runtime and scheduler',
        description: 'Balance throughput, context capacity, and desktop memory headroom.',
        fields: [
            'kv_cache_precision',
            'dynamic_quantization_group_size',
            'prefill_chunk_tokens',
            'cache_size_gb',
            'max_num_seqs',
            'enable_prefix_caching',
            'dynamic_split_fuse',
        ],
    },
    {
        title: 'Generation defaults',
        description: 'Defaults used only when the client does not provide its own values.',
        fields: ['max_tokens', 'temperature', 'top_p', 'top_k', 'enable_thinking'],
    },
]);

const STATE_META = Object.freeze({
    loading: {
        label: 'Loading',
        detail: 'The service is starting or loading the selected model.',
        icon: 'content-loading-symbolic',
    },
    running: {
        label: 'Running',
        detail: 'The OpenAI-compatible endpoint is ready for requests.',
        icon: 'media-record-symbolic',
    },
    stopped: {
        label: 'Stopped',
        detail: 'The service is not running. Settings remain available for editing.',
        icon: 'media-playback-stop-symbolic',
    },
    error: {
        label: 'Error',
        detail: 'The service needs attention. Open the logs for diagnostic details.',
        icon: 'dialog-error-symbolic',
    },
});

function decodeBytes(bytes) {
    return new TextDecoder().decode(bytes);
}

function encodeText(text) {
    return new TextEncoder().encode(text);
}

function readJson(path) {
    const [ok, contents] = Gio.File.new_for_path(path).load_contents(null);
    if (!ok)
        throw new Error(`Unable to read ${path}`);
    return JSON.parse(decodeBytes(contents));
}

function writeJsonAtomically(path, value) {
    const directory = GLib.path_get_dirname(path);
    if (GLib.mkdir_with_parents(directory, 0o700) < 0)
        throw new Error('Unable to create the settings directory.');

    Gio.File.new_for_path(path).replace_contents(
        encodeText(`${JSON.stringify(value, null, 2)}\n`),
        null,
        false,
        Gio.FileCreateFlags.REPLACE_DESTINATION,
        null,
    );
}

function canonicalPath(path) {
    return GLib.canonicalize_filename(path, null);
}

function isRegularNonEmptyFile(path) {
    try {
        const info = Gio.File.new_for_path(path).query_info(
            'standard::type,standard::size',
            Gio.FileQueryInfoFlags.NOFOLLOW_SYMLINKS,
            null,
        );
        return info.get_file_type() === Gio.FileType.REGULAR && info.get_size() > 0;
    } catch (_error) {
        return false;
    }
}

function isCompleteModelExport(path) {
    if (typeof path !== 'string' || path.trim() === '')
        return false;
    const directory = canonicalPath(path);
    const hasFile = name => isRegularNonEmptyFile(GLib.build_filenamev([directory, name]));
    if (!MODEL_EXPORT_MARKERS.every(hasFile)) {
        // Not a VLM-shaped export (multi-component: language/text/vision-embeddings IR).
        // Fall back to the plain single-file LLM export shape (e.g. Nanbeige): a bare
        // openvino_model.xml/.bin with no vision components or chat_template.jinja.
        return LLM_MODEL_MARKERS.every(hasFile);
    }
    try {
        const config = readJson(GLib.build_filenamev([directory, 'config.json']));
        if (config.model_type === 'qwen3_5') {
            return QWEN35_MODEL_MARKERS.every(name =>
                isRegularNonEmptyFile(GLib.build_filenamev([directory, name])));
        }
        return true;
    } catch (_error) {
        return false;
    }
}

function readModelType(path) {
    try {
        const config = readJson(GLib.build_filenamev([path, 'config.json']));
        return typeof config.model_type === 'string' ? config.model_type : null;
    } catch (_error) {
        return null;
    }
}

// Per-model tuned defaults, keyed by config.json's model_type. Measured/verified against
// results/benchmark-results.json on this machine. Applied automatically when the model
// dropdown selection changes so switching models always loads correct fastest settings.
const MODEL_DEFAULT_PROFILES = Object.freeze({
    qwen3_5: Object.freeze({
        profile: 'sparse', kv_cache_precision: 'u4', dynamic_quantization_group_size: 0,
        prefill_chunk_tokens: 2048, cache_size_gb: 8, max_num_seqs: 1,
        enable_prefix_caching: true, dynamic_split_fuse: true,
        enable_prompt_lookup: true, num_assistant_tokens: 3, max_ngram_size: 3,
        max_tokens: 4096, temperature: 0.6, top_p: 0.95, top_k: 20,
        enable_thinking: false, cache_dir: '',
    }),
    nanbeige: Object.freeze({
        // kv_cache_precision: u8 measured marginally best for nanbeige short-context
        // (u4/u8/f16 within 3%; u8 = 16.96 tok/s vs u4 = 16.44 tok/s at 502-tok prompt).
        // enable_thinking: false — with true, model fills entire token budget with thinking
        // tokens and never emits content (confirmed empirically: empty choices[].message.content
        // on France/9.11 prompts at any max_tokens ≤ 200; coherent with false).
        profile: 'sparse', kv_cache_precision: 'u8', dynamic_quantization_group_size: 0,
        prefill_chunk_tokens: 2048, cache_size_gb: 8, max_num_seqs: 1,
        enable_prefix_caching: true, dynamic_split_fuse: true,
        enable_prompt_lookup: true, num_assistant_tokens: 3, max_ngram_size: 3,
        max_tokens: 4096, temperature: 0.6, top_p: 0.95, top_k: 20,
        enable_thinking: false, cache_dir: '',
    }),
});

function deriveModelName(path) {
    return GLib.path_get_basename(path)
        .replace(/(?:[-_](?:openvino|ov)(?:[-_]?ir)?|[-_]ir)$/i, '')
        .replace(/_/g, '-') || GLib.path_get_basename(path);
}

function formatModelLabel(name) {
    const acronyms = new Set(['llm', 'vlm', 'mtp', 'ov', 'ir']);
    return String(name).split(/[-_\s]+/).filter(Boolean).map(part => {
        if (acronyms.has(part.toLowerCase()) || /^\d+(?:\.\d+)?b$/i.test(part))
            return part.toUpperCase();
        return `${part[0].toUpperCase()}${part.slice(1)}`;
    }).join(' ');
}

function discoverModels(root, currentPath = null, currentName = null) {
    const models = [];
    const visited = new Set();
    const currentCanonical = currentPath ? canonicalPath(currentPath) : null;

    const addModel = (path, complete = true) => {
        const canonical = canonicalPath(path);
        if (models.some(model => model.path === canonical))
            return;
        const apiName = canonical === currentCanonical && currentName
            ? String(currentName)
            : deriveModelName(canonical);
        const label = `${formatModelLabel(apiName)}${complete ? '' : ' (configured, incomplete)'}`;
        const modelType = complete ? readModelType(canonical) : null;
        models.push({path: canonical, apiName, label, complete, modelType});
    };

    const scan = (path, depth) => {
        const canonical = canonicalPath(path);
        if (visited.has(canonical))
            return;
        visited.add(canonical);
        if (isCompleteModelExport(canonical)) {
            addModel(canonical);
            return;
        }
        if (depth <= 0)
            return;

        let enumerator = null;
        try {
            enumerator = Gio.File.new_for_path(canonical).enumerate_children(
                'standard::name,standard::type',
                Gio.FileQueryInfoFlags.NOFOLLOW_SYMLINKS,
                null,
            );
            for (let info = enumerator.next_file(null); info; info = enumerator.next_file(null)) {
                if (info.get_file_type() !== Gio.FileType.DIRECTORY)
                    continue;
                scan(GLib.build_filenamev([canonical, info.get_name()]), depth - 1);
            }
        } catch (_error) {
            // Unreadable directories are ignored; valid sibling exports remain selectable.
        } finally {
            if (enumerator) {
                try {
                    enumerator.close(null);
                } catch (_error) {
                    // Closing a failed enumerator must not hide valid sibling exports.
                }
            }
        }
    };

    scan(root, 2);
    if (currentCanonical && !models.some(model => model.path === currentCanonical))
        addModel(currentCanonical, isCompleteModelExport(currentCanonical));

    models.sort((left, right) => left.label.localeCompare(right.label));
    const labelCounts = new Map();
    for (const model of models)
        labelCounts.set(model.label, (labelCounts.get(model.label) ?? 0) + 1);
    for (const model of models) {
        if (labelCounts.get(model.label) > 1)
            model.label = `${model.label} (${GLib.path_get_basename(model.path)})`;
    }
    return models;
}

function preserveModelApiName(models, path, apiName) {
    const canonical = canonicalPath(path);
    const model = models.find(option => option.path === canonical);
    if (!model)
        return false;
    model.apiName = String(apiName);
    return true;
}

function validateSettingValue(value, definition) {
    if (definition.optional && typeof value === 'string' && value.trim() === '')
        return null;
    switch (definition.type) {
    case 'string':
        if (typeof value !== 'string' || value.trim() === '')
            return 'A non-empty value is required.';
        break;
    case 'path': {
        if (typeof value !== 'string' || value.trim() === '')
            return 'A model directory is required.';
        if (!GLib.path_is_absolute(value))
            return 'Use an absolute directory path.';
        const type = Gio.File.new_for_path(value).query_file_type(Gio.FileQueryInfoFlags.NONE, null);
        if (type !== Gio.FileType.DIRECTORY)
            return 'The selected model directory does not exist.';
        break;
    }
    case 'choice':
        if (!definition.choices.includes(value))
            return 'Select one of the available values.';
        break;
    case 'integer':
        if (!Number.isInteger(value))
            return 'Enter a whole number.';
        break;
    case 'number':
        if (!Number.isFinite(value))
            return 'Enter a valid number.';
        break;
    case 'boolean':
        if (typeof value !== 'boolean')
            return 'Choose on or off.';
        break;
    }

    if ((definition.type === 'integer' || definition.type === 'number') &&
        Number.isFinite(definition.minimum) && value < definition.minimum)
        return `Minimum: ${definition.minimum}.`;
    if ((definition.type === 'integer' || definition.type === 'number') &&
        Number.isFinite(definition.maximum) && value > definition.maximum)
        return `Maximum: ${definition.maximum}.`;
    return null;
}

function assertSchema(schema) {
    if (!schema || Array.isArray(schema) || typeof schema !== 'object')
        throw new Error('The settings schema must be a JSON object.');

    for (const [key, definition] of Object.entries(schema)) {
        if (!definition || typeof definition !== 'object')
            throw new Error(`Schema field “${key}” is not an object.`);
        if (typeof definition.label !== 'string' || definition.label.trim() === '')
            throw new Error(`Schema field “${key}” has no label.`);
        if (typeof definition.description !== 'string' || definition.description.trim() === '')
            throw new Error(`Schema field “${key}” has no description.`);
        if (!['string', 'path', 'choice', 'integer', 'number', 'boolean'].includes(definition.type))
            throw new Error(`Schema field “${key}” has unsupported type “${definition.type}”.`);
        if (definition.type === 'choice' && (!Array.isArray(definition.choices) || definition.choices.length === 0))
            throw new Error(`Schema field “${key}” has no choices.`);
    }
}

function parseProperties(output) {
    const properties = {};
    for (const line of output.split('\n')) {
        const separator = line.indexOf('=');
        if (separator > 0)
            properties[line.slice(0, separator)] = line.slice(separator + 1);
    }
    return properties;
}

function formatBytes(rawValue) {
    const value = Number(rawValue);
    if (!Number.isFinite(value) || value < 0)
        return 'Not available';

    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let scaled = value;
    let index = 0;
    while (scaled >= 1024 && index < units.length - 1) {
        scaled /= 1024;
        index += 1;
    }
    const digits = index === 0 || scaled >= 10 ? 0 : 1;
    return `${scaled.toFixed(digits)} ${units[index]}`;
}

function createIconLabelButton(label, iconName, properties = {}) {
    return new Gtk.Button({
        ...properties,
        child: new Adw.ButtonContent({label, icon_name: iconName}),
    });
}

async function runCommand(argv) {
    const process = Gio.Subprocess.new(
        argv,
        Gio.SubprocessFlags.STDOUT_PIPE | Gio.SubprocessFlags.STDERR_PIPE,
    );
    const [stdout, stderr] = await process.communicate_utf8_async(null, null);
    if (!process.get_successful()) {
        const detail = stderr.trim() || stdout.trim() || `Command exited with status ${process.get_exit_status()}`;
        throw new Error(detail);
    }
    return stdout;
}

function loadStyles() {
    const display = Gdk.Display.get_default();
    if (!display)
        return;

    const provider = new Gtk.CssProvider();
    try {
        provider.load_from_path(CSS_PATH);
        Gtk.StyleContext.add_provider_for_display(
            display,
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
    } catch (error) {
        console.warn(`Unable to load application styles: ${error.message}`);
    }
}

const ControlCenterWindow = GObject.registerClass(
class ControlCenterWindow extends Adw.ApplicationWindow {
    _init(application) {
        super._init({
            application,
            title: 'Local Model Control Center',
            default_width: 960,
            default_height: 760,
        });

        this.schema = null;
        this.settings = {};
        this.editors = new Map();
        this.models = [];
        this.serviceState = 'loading';
        this.healthFailureCount = 0;
        this.refreshInFlight = false;
        this.actionInFlight = false;
        this.saving = false;
        this.dirty = false;
        this.refreshSource = 0;
        this.http = new Soup.Session({timeout: 2});

        this._buildShell();
        this._loadConfiguration();
        this._updateDashboardFromSettings();
        this._setServiceState('loading');
        void this._refreshService();

        this.refreshSource = GLib.timeout_add_seconds(
            GLib.PRIORITY_DEFAULT,
            REFRESH_SECONDS,
            () => {
                void this._refreshService();
                return GLib.SOURCE_CONTINUE;
            },
        );

        this.connect('close-request', () => {
            if (this.refreshSource) {
                GLib.source_remove(this.refreshSource);
                this.refreshSource = 0;
            }
            return false;
        });
    }

    _buildShell() {
        this.stack = new Adw.ViewStack();
        this.stack.set_vexpand(true);

        const dashboard = this._buildDashboard();
        this.stack.add_titled_with_icon(dashboard, 'overview', 'Overview', 'view-grid-symbolic');

        this.settingsPage = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            vexpand: true,
        });
        this.stack.add_titled_with_icon(this.settingsPage, 'settings', 'Settings', 'preferences-system-symbolic');

        const showSettings = new Gio.SimpleAction({name: 'show-settings'});
        showSettings.connect('activate', () => this.stack.set_visible_child_name('settings'));
        this.add_action(showSettings);
        const showOverview = new Gio.SimpleAction({name: 'show-overview'});
        showOverview.connect('activate', () => this.stack.set_visible_child_name('overview'));
        this.add_action(showOverview);
        this.get_application().set_accels_for_action('win.show-settings', ['<Control>comma']);
        this.get_application().set_accels_for_action('win.show-overview', ['<Control>1']);

        const switcherTitle = new Adw.ViewSwitcherTitle({stack: this.stack});
        const header = new Adw.HeaderBar({title_widget: switcherTitle});

        const refreshButton = new Gtk.Button({
            icon_name: 'view-refresh-symbolic',
            tooltip_text: 'Refresh service status',
        });
        refreshButton.update_property(
            [Gtk.AccessibleProperty.LABEL],
            ['Refresh service status'],
        );
        refreshButton.connect('clicked', () => void this._refreshService(true));
        header.pack_end(refreshButton);

        const toolbarView = new Adw.ToolbarView();
        toolbarView.add_top_bar(header);
        toolbarView.set_content(this.stack);

        const bottomSwitcher = new Adw.ViewSwitcherBar({stack: this.stack});
        switcherTitle.bind_property(
            'title-visible',
            bottomSwitcher,
            'reveal',
            GObject.BindingFlags.SYNC_CREATE,
        );
        toolbarView.add_bottom_bar(bottomSwitcher);

        this.toastOverlay = new Adw.ToastOverlay({child: toolbarView});
        this.set_content(this.toastOverlay);
    }

    _buildDashboard() {
        const pageBox = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            spacing: SPACE.lg,
            margin_top: SPACE.xl,
            margin_bottom: SPACE.xl,
            margin_start: SPACE.lg,
            margin_end: SPACE.lg,
        });

        const heading = new Gtk.Label({
            label: 'Local inference, at a glance',
            xalign: 0,
            wrap: true,
        });
        heading.add_css_class('title-1');
        pageBox.append(heading);

        const intro = new Gtk.Label({
            label: 'Operate the local OpenVINO service and keep its runtime configuration in one place.',
            xalign: 0,
            wrap: true,
        });
        intro.add_css_class('dim-label');
        pageBox.append(intro);

        const hero = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            spacing: SPACE.lg,
            accessible_role: Gtk.AccessibleRole.GROUP,
        });
        hero.add_css_class('service-hero');

        const stateRow = new Gtk.Box({
            orientation: Gtk.Orientation.HORIZONTAL,
            spacing: SPACE.md,
        });
        this.stateIcon = new Gtk.Image({pixel_size: 24});
        this.stateIcon.add_css_class('state-icon');
        stateRow.append(this.stateIcon);

        const stateCopy = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            spacing: SPACE.xs,
            hexpand: true,
        });
        this.stateLabel = new Gtk.Label({xalign: 0});
        this.stateLabel.add_css_class('title-2');
        this.stateDetail = new Gtk.Label({xalign: 0, wrap: true});
        this.stateDetail.add_css_class('dim-label');
        stateCopy.append(this.stateLabel);
        stateCopy.append(this.stateDetail);
        stateRow.append(stateCopy);

        this.statePill = new Gtk.Label({xalign: 0.5, valign: Gtk.Align.CENTER});
        this.statePill.add_css_class('state-pill');
        stateRow.append(this.statePill);

        const narrowBreakpoint = new Adw.Breakpoint({
            condition: Adw.BreakpointCondition.parse('max-width: 600px'),
        });
        narrowBreakpoint.connect('apply', () => this.statePill.set_visible(false));
        narrowBreakpoint.connect('unapply', () => this.statePill.set_visible(true));
        hero.append(stateRow);

        const actions = new Gtk.FlowBox({
            selection_mode: Gtk.SelectionMode.NONE,
            min_children_per_line: 1,
            max_children_per_line: 4,
            row_spacing: SPACE.sm,
            column_spacing: SPACE.sm,
            homogeneous: false,
        });
        narrowBreakpoint.connect('apply', () => actions.set_max_children_per_line(2));
        narrowBreakpoint.connect('unapply', () => actions.set_max_children_per_line(4));
        this.add_breakpoint(narrowBreakpoint);
        actions.add_css_class('service-actions');

        this.startButton = createIconLabelButton('Start', 'media-playback-start-symbolic');
        this.startButton.add_css_class('suggested-action');
        this.startButton.connect('clicked', () => void this._serviceAction('start'));
        actions.insert(this.startButton, -1);

        this.stopButton = createIconLabelButton('Stop', 'media-playback-stop-symbolic');
        this.stopButton.add_css_class('destructive-action');
        this.stopButton.connect('clicked', () => void this._serviceAction('stop'));
        actions.insert(this.stopButton, -1);

        this.restartButton = createIconLabelButton('Restart', 'view-refresh-symbolic');
        this.restartButton.connect('clicked', () => void this._serviceAction('restart'));
        actions.insert(this.restartButton, -1);


        const logsButton = createIconLabelButton('Open logs', 'text-x-generic-symbolic');
        logsButton.connect('clicked', () => void this._showLogs());
        actions.insert(logsButton, -1);
        hero.append(actions);
        pageBox.append(hero);

        const detailsGroup = new Adw.PreferencesGroup({
            title: 'Service details',
            description: 'Live process information is read from the user service; model details come from saved settings and health.',
        });
        this.overviewModelSelector = new Adw.ComboRow({
            title: 'Active model',
            subtitle: 'Switch the loaded model. Applies that model\u2019s tuned defaults, saves, and restarts.',
            icon_name: 'view-list-symbolic',
            sensitive: false,
        });
        this.overviewModelSelector.set_model(Gtk.StringList.new(['Loading\u2026']));
        detailsGroup.add(this.overviewModelSelector);



        this.modelRow = new Adw.ActionRow({
            title: 'Model',
            icon_name: 'system-run-symbolic',
            subtitle_lines: 3,
        });
        detailsGroup.add(this.modelRow);

        this.profileRow = new Adw.ActionRow({
            title: 'Profile',
            icon_name: 'power-profile-performance-symbolic',
        });
        detailsGroup.add(this.profileRow);

        this.processRow = new Adw.ActionRow({
            title: 'Process',
            icon_name: 'utilities-system-monitor-symbolic',
        });
        this.processValue = new Gtk.Label({valign: Gtk.Align.CENTER});
        this.processValue.add_css_class('metric-value');
        this.processRow.add_suffix(this.processValue);
        detailsGroup.add(this.processRow);

        this.memoryRow = new Adw.ActionRow({
            title: 'Memory',
            icon_name: 'drive-harddisk-symbolic',
            subtitle: 'Current memory attributed to the service cgroup',
        });
        this.memoryValue = new Gtk.Label({valign: Gtk.Align.CENTER});
        this.memoryValue.add_css_class('metric-value');
        this.memoryRow.add_suffix(this.memoryValue);
        detailsGroup.add(this.memoryRow);

        pageBox.append(detailsGroup);
        const statsGroup = new Adw.PreferencesGroup({
            title: 'Last request performance',
            description: 'Metrics from the most recent completion, reported by the running model server.',
        });

        this.throughputRow = new Adw.ActionRow({
            title: 'Speed',
            icon_name: 'speedometer-symbolic',
            subtitle: 'Prefill (prompt) and decode (generation) tokens per second',
        });
        this.throughputValue = new Gtk.Label({valign: Gtk.Align.CENTER});
        this.throughputValue.add_css_class('metric-value');
        this.throughputRow.add_suffix(this.throughputValue);
        statsGroup.add(this.throughputRow);

        this.tokensRow = new Adw.ActionRow({
            title: 'Tokens',
            icon_name: 'view-list-symbolic',
            subtitle: 'Prompt, generated, and total tokens for the last request',
        });
        this.tokensValue = new Gtk.Label({valign: Gtk.Align.CENTER});
        this.tokensValue.add_css_class('metric-value');
        this.tokensRow.add_suffix(this.tokensValue);
        statsGroup.add(this.tokensRow);

        this.latencyRow = new Adw.ActionRow({
            title: 'Latency',
            icon_name: 'alarm-symbolic',
            subtitle: 'Time to first token and total generation time',
        });
        this.latencyValue = new Gtk.Label({valign: Gtk.Align.CENTER});
        this.latencyValue.add_css_class('metric-value');
        this.latencyRow.add_suffix(this.latencyValue);
        statsGroup.add(this.latencyRow);

        this.requestsRow = new Adw.ActionRow({
            title: 'Requests served',
            icon_name: 'emblem-ok-symbolic',
            subtitle: 'Completions handled since the server started',
        });
        this.requestsValue = new Gtk.Label({valign: Gtk.Align.CENTER});
        this.requestsValue.add_css_class('metric-value');
        this.requestsRow.add_suffix(this.requestsValue);
        statsGroup.add(this.requestsRow);

        this._resetStats();
        pageBox.append(statsGroup);

        const clamp = new Adw.Clamp({
            maximum_size: 900,
            tightening_threshold: 700,
            child: pageBox,
        });
        const scroll = new Gtk.ScrolledWindow({
            child: clamp,
            hscrollbar_policy: Gtk.PolicyType.NEVER,
            vexpand: true,
        });
        return scroll;
    }

    _buildSettingsPage() {
        const content = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            spacing: SPACE.lg,
            margin_top: SPACE.xl,
            margin_bottom: SPACE.xl,
            margin_start: SPACE.lg,
            margin_end: SPACE.lg,
        });

        const titleRow = new Gtk.Box({
            orientation: Gtk.Orientation.HORIZONTAL,
            spacing: SPACE.md,
        });
        const titleCopy = new Gtk.Box({
            orientation: Gtk.Orientation.VERTICAL,
            spacing: SPACE.xs,
            hexpand: true,
        });
        const title = new Gtk.Label({label: 'Configuration', xalign: 0, wrap: true});
        title.add_css_class('title-1');
        const subtitle = new Gtk.Label({
            label: 'Changes are written only when you save. Restarting is always an explicit action.',
            xalign: 0,
            wrap: true,
        });
        subtitle.add_css_class('dim-label');
        titleCopy.append(title);
        titleCopy.append(subtitle);
        titleRow.append(titleCopy);

        this.discardButton = createIconLabelButton('Discard', 'edit-undo-symbolic', {
            valign: Gtk.Align.CENTER,
            sensitive: false,
        });
        this.discardButton.connect('clicked', () => this._discardChanges());
        titleRow.append(this.discardButton);
        content.append(titleRow);

        this.dirtyBanner = new Adw.Banner({
            title: 'You have unsaved changes',
            revealed: false,
        });
        content.append(this.dirtyBanner);

        const groupedFields = new Set();
        for (const groupDefinition of GROUPS) {
            const fields = groupDefinition.fields.filter(field => this.schema[field]);
            if (fields.length === 0)
                continue;

            const group = new Adw.PreferencesGroup({
                title: groupDefinition.title,
                description: groupDefinition.description,
            });
            for (const field of fields) {
                group.add(this._createSettingRow(field, this.schema[field]));
                groupedFields.add(field);
            }
            content.append(group);
        }

        const remaining = Object.keys(this.schema).filter(field => !groupedFields.has(field));
        if (remaining.length > 0) {
            const group = new Adw.PreferencesGroup({
                title: 'Additional settings',
                description: 'Settings provided by the active schema.',
            });
            for (const field of remaining)
                group.add(this._createSettingRow(field, this.schema[field]));
            content.append(group);
        }

        const actionBox = new Gtk.Box({
            orientation: Gtk.Orientation.HORIZONTAL,
            spacing: SPACE.sm,
            halign: Gtk.Align.END,
        });
        this.saveButton = createIconLabelButton('Save', 'document-save-symbolic', {
            sensitive: false,
        });
        this.saveButton.connect('clicked', () => void this._saveSettings(false));
        actionBox.append(this.saveButton);

        this.saveRestartButton = createIconLabelButton('Save & Restart', 'view-refresh-symbolic');
        this.saveRestartButton.add_css_class('suggested-action');
        this.saveRestartButton.connect('clicked', () => void this._saveSettings(true));
        actionBox.append(this.saveRestartButton);
        content.append(actionBox);

        const clamp = new Adw.Clamp({
            maximum_size: 900,
            tightening_threshold: 700,
            child: content,
        });
        const scroll = new Gtk.ScrolledWindow({
            child: clamp,
            hscrollbar_policy: Gtk.PolicyType.NEVER,
            vexpand: true,
        });
        this.settingsPage.append(scroll);
    }

    _loadConfiguration() {
        try {
            this.schema = readJson(SCHEMA_PATH);
            assertSchema(this.schema);
            this.settings = readJson(SETTINGS_PATH);
            if (!this.settings || Array.isArray(this.settings) || typeof this.settings !== 'object')
                throw new Error('The settings file must contain a JSON object.');
            this.models = discoverModels(
                MODELS_ROOT,
                this.settings.model_dir,
                this.settings.model_name,
            );
            this._buildSettingsPage();
            this._populateOverviewModelSelector();
        } catch (error) {
            this._buildSettingsError(error);
        }
    }

    _buildSettingsError(error) {
        const status = new Adw.StatusPage({
            icon_name: 'dialog-error-symbolic',
            title: 'Settings unavailable',
            description: error.message,
            vexpand: true,
        });
        this.settingsPage.append(status);
        this._toast(`Settings could not be loaded: ${error.message}`, 6);
    }

    _populateOverviewModelSelector() {
        if (!this.overviewModelSelector)
            return;
        if (this.models.length === 0) {
            this.overviewModelSelector.set_model(
                Gtk.StringList.new(['No complete OpenVINO models found']));
            this.overviewModelSelector.set_sensitive(false);
            return;
        }
        this.overviewModelSelector.set_model(
            Gtk.StringList.new(this.models.map(m => m.label)));
        const currentPath = typeof this.settings.model_dir === 'string'
            ? canonicalPath(this.settings.model_dir)
            : '';
        this.overviewModelSelector.set_selected(
            Math.max(0, this.models.findIndex(m => m.path === currentPath)));
        this.overviewModelSelector.set_sensitive(true);
        this.overviewModelSelector.connect('notify::selected', () => {
            if (this._syncingModelSelectors)
                return;
            void this._quickSwitchModel(this.overviewModelSelector.get_selected());
        });
    }

    _createModelRow(key, definition) {
        const available = this.models.length > 0;
        const labels = available
            ? this.models.map(model => model.label)
            : ['No complete OpenVINO models found'];
        const currentPath = typeof this.settings[key] === 'string'
            ? canonicalPath(this.settings[key])
            : '';
        const selected = available
            ? Math.max(0, this.models.findIndex(model => model.path === currentPath))
            : 0;
        const description = available
            ? `${definition.description} ${this.models.length} model${this.models.length === 1 ? '' : 's'} detected in ${MODELS_ROOT}.`
            : `${definition.description} No complete exports were found in ${MODELS_ROOT}.`;
        const widget = new Adw.ComboRow({
            model: Gtk.StringList.new(labels),
            selected,
            title: definition.label,
            subtitle: description,
            sensitive: available,
        });
        const readValue = () => this.models[widget.get_selected()]?.path ?? '';
        widget.connect('notify::selected', () => {
            if (this._syncingModelSelectors)
                return;
            const model = this.models[widget.get_selected()];
            const nameEditor = this.editors.get('model_name');
            if (model && nameEditor && nameEditor.widget.get_text() !== model.apiName)
                nameEditor.widget.set_text(model.apiName);
            if (model && model.modelType && MODEL_DEFAULT_PROFILES[model.modelType])
                this._applyModelDefaults(MODEL_DEFAULT_PROFILES[model.modelType], model.apiName);
            if (this.overviewModelSelector && this.overviewModelSelector.get_selected() !== widget.get_selected()) {
                this._syncingModelSelectors = true;
                try {
                    this.overviewModelSelector.set_selected(widget.get_selected());
                } finally {
                    this._syncingModelSelectors = false;
                }
            }
            this._settingChanged(key);
        });
        this.editors.set(key, {
            widget,
            row: widget,
            readValue,
            description,
            definition,
        });
        return widget;
    }

    _createSettingRow(key, definition) {
        if (key === 'model_dir')
            return this._createModelRow(key, definition);
        const value = this.settings[key];
        const row = new Adw.ActionRow({
            title: definition.label,
            subtitle: definition.description,
        });
        let widget;
        let readValue;

        switch (definition.type) {
        case 'boolean': {
            widget = new Gtk.Switch({
                active: typeof value === 'boolean' ? value : false,
                valign: Gtk.Align.CENTER,
            });
            readValue = () => widget.get_active();
            widget.connect('notify::active', () => this._settingChanged(key));
            break;
        }
        case 'choice': {
            const choices = definition.choices.map(choice => String(choice));
            const initial = Math.max(0, choices.indexOf(String(value ?? choices[0])));
            widget = new Adw.ComboRow({
                model: Gtk.StringList.new(choices),
                selected: initial,
                title: definition.label,
                subtitle: definition.description,
            });
            readValue = () => choices[widget.get_selected()];
            widget.connect('notify::selected', () => this._settingChanged(key));
            this.editors.set(key, {
                widget,
                row: widget,
                readValue,
                description: definition.description,
                definition,
            });
            return widget;
        }
        case 'integer':
        case 'number': {
            const lower = Number.isFinite(definition.minimum) ? definition.minimum : -1000000;
            const upper = Number.isFinite(definition.maximum) ? definition.maximum : 1000000;
            const step = Number.isFinite(definition.step)
                ? definition.step
                : definition.type === 'integer' ? 1 : 0.1;
            const initial = Number.isFinite(value) ? value : lower;
            const adjustment = new Gtk.Adjustment({
                lower,
                upper,
                step_increment: step,
                page_increment: step * 10,
                value: Math.min(upper, Math.max(lower, initial)),
            });
            widget = new Gtk.SpinButton({
                adjustment,
                digits: definition.type === 'integer' ? 0 : Math.max(1, this._decimalPlaces(step)),
                numeric: true,
                valign: Gtk.Align.CENTER,
                width_chars: 8,
            });
            readValue = () => definition.type === 'integer'
                ? widget.get_value_as_int()
                : widget.get_value();
            widget.connect('value-changed', () => this._settingChanged(key));
            break;
        }
        case 'path':
        case 'string':
        default: {
            widget = new Gtk.Entry({
                text: typeof value === 'string' ? value : '',
                valign: Gtk.Align.CENTER,
                width_chars: definition.type === 'path' ? 18 : 16,
            });
            widget.set_placeholder_text(definition.type === 'path' ? '/path/to/openvino/model' : definition.label);
            widget.set_tooltip_text(definition.description);
            readValue = () => widget.get_text().trim();
            widget.connect('changed', () => this._settingChanged(key));
            break;
        }
        }

        widget.update_property(
            [Gtk.AccessibleProperty.LABEL, Gtk.AccessibleProperty.DESCRIPTION],
            [definition.label, definition.description],
        );
        row.add_suffix(widget);
        row.set_activatable_widget(widget);
        this.editors.set(key, {
            widget,
            row,
            readValue,
            description: definition.description,
            definition,
        });
        return row;
    }

    _decimalPlaces(value) {
        const text = String(value);
        return text.includes('.') ? text.length - text.indexOf('.') - 1 : 0;
    }

    _settingChanged(key) {
        this._clearFieldError(key);
        this._setDirty(true);
    }

    _applyModelDefaults(defaults, apiName) {
        for (const [key, value] of Object.entries(defaults)) {
            const editor = this.editors.get(key);
            if (!editor)
                continue;
            const type = editor.definition.type;
            if (type === 'boolean')
                editor.widget.set_active(Boolean(value));
            else if (type === 'choice') {
                const choices = editor.definition.choices.map(choice => String(choice));
                editor.widget.set_selected(Math.max(0, choices.indexOf(String(value))));
            } else if (type === 'integer' || type === 'number')
                editor.widget.set_value(Number(value));
            else
                editor.widget.set_text(typeof value === 'string' ? value : '');
            this._clearFieldError(key);
        }
        this._toast(`Applied tuned defaults for ${apiName} (maximum PP/TG for this model).`);
    }

    async _quickSwitchModel(index) {
        const model = this.models[index];
        if (!model)
            return;
        // Sync the Settings-page model_dir dropdown (which drives _collectAndValidate on save).
        this._syncingModelSelectors = true;
        try {
            const modelEditor = this.editors.get('model_dir');
            if (modelEditor && modelEditor.widget.get_selected() !== index)
                modelEditor.widget.set_selected(index);
            const nameEditor = this.editors.get('model_name');
            if (nameEditor && nameEditor.widget.get_text() !== model.apiName)
                nameEditor.widget.set_text(model.apiName);
            if (model.modelType && MODEL_DEFAULT_PROFILES[model.modelType])
                this._applyModelDefaults(MODEL_DEFAULT_PROFILES[model.modelType], model.apiName);
        } finally {
            this._syncingModelSelectors = false;
        }
        // Overview is action-oriented: persist + restart immediately so the switch takes effect.
        this._setDirty(true);
        await this._saveSettings(true);
    }

    _setDirty(dirty) {
        this.dirty = dirty;
        if (!this.schema)
            return;
        this.dirtyBanner.set_revealed(dirty);
        this.discardButton.set_sensitive(dirty && !this.saving);
        this.saveButton.set_sensitive(dirty && !this.saving);
        this.saveRestartButton.set_sensitive(!this.saving);
    }

    _discardChanges() {
        for (const [key, editor] of this.editors) {
            const value = this.settings[key];
            const type = editor.definition.type;
            this._clearFieldError(key);
            if (key === 'model_dir') {
                const currentPath = typeof value === 'string' ? canonicalPath(value) : '';
                const selected = Math.max(0, this.models.findIndex(model => model.path === currentPath));
                editor.widget.set_selected(selected);
                continue;
            }
            if (type === 'boolean')
                editor.widget.set_active(Boolean(value));
            else if (type === 'choice') {
                const choices = editor.definition.choices.map(choice => String(choice));
                editor.widget.set_selected(Math.max(0, choices.indexOf(String(value ?? choices[0]))));
            } else if (type === 'integer' || type === 'number')
                editor.widget.set_value(Number(value));
            else
                editor.widget.set_text(typeof value === 'string' ? value : '');
        }
        this._setDirty(false);
        this._toast('Unsaved changes discarded');
    }

    _collectAndValidate() {
        const values = {};
        let firstInvalid = null;

        for (const [key, editor] of this.editors) {
            this._clearFieldError(key);
            const value = editor.readValue();
            const error = this._validateValue(key, value, editor.definition);
            if (error) {
                this._showFieldError(key, error);
                firstInvalid ??= editor;
            } else {
                values[key] = value;
            }
        }

        if (firstInvalid) {
            firstInvalid.widget.grab_focus();
            throw new Error('Correct the highlighted settings before saving.');
        }
        return values;
    }

    _validateValue(key, value, definition) {
        const error = validateSettingValue(value, definition);
        if (error)
            return error;
        if (key === 'model_dir' && !isCompleteModelExport(value))
            return 'Select a complete OpenVINO model export.';
        return null;
    }

    _showFieldError(key, message) {
        const editor = this.editors.get(key);
        editor.row.add_css_class('setting-error');
        editor.row.set_subtitle(`${editor.description}\n${message}`);
        editor.widget.update_property(
            [Gtk.AccessibleProperty.INVALID, Gtk.AccessibleProperty.DESCRIPTION],
            [Gtk.AccessibleInvalidState.TRUE, `${editor.description} ${message}`],
        );
    }

    _clearFieldError(key) {
        const editor = this.editors.get(key);
        if (!editor)
            return;
        editor.row.remove_css_class('setting-error');
        editor.row.set_subtitle(editor.description);
        editor.widget.update_property(
            [Gtk.AccessibleProperty.INVALID, Gtk.AccessibleProperty.DESCRIPTION],
            [Gtk.AccessibleInvalidState.FALSE, editor.description],
        );
    }

    async _saveSettings(restart) {
        if (this.saving || !this.schema)
            return;

        let values;
        try {
            values = this._collectAndValidate();
        } catch (error) {
            this._toast(error.message, 5);
            return;
        }

        this.saving = true;
        this._setDirty(this.dirty);
        try {
            const merged = {...this.settings, ...values};
            writeJsonAtomically(SETTINGS_PATH, merged);
            this.settings = merged;
            preserveModelApiName(this.models, merged.model_dir, merged.model_name);
            this._setDirty(false);
            this._updateDashboardFromSettings();

            if (!restart) {
                this._toast('Settings saved. Restart when you are ready.');
                return;
            }

            try {
                this.actionInFlight = true;
                this._setActionSensitivity();
                this._setServiceState('loading', 'Settings saved. The service is restarting with the new configuration.');
                await runCommand(['systemctl', '--user', 'restart', SERVICE]);
                this._toast('Settings saved and service restarted.');
            } catch (error) {
                this._toast(`Settings saved, but restart failed: ${error.message}`, 6);
                this._setServiceState('error', error.message);
            } finally {
                this.actionInFlight = false;
                this._setActionSensitivity();
                void this._refreshService(true);
            }
        } catch (error) {
            this._toast(`Settings were not saved: ${error.message}`, 6);
        } finally {
            this.saving = false;
            this._setDirty(this.dirty);
        }
    }

    _updateDashboardFromSettings(health = null) {
        const name = health?.model ?? this.settings.model_name ?? 'Not configured';
        const path = this.settings.model_dir ?? 'No model directory selected';
        const profile = health?.profile ?? this.settings.profile ?? 'Not configured';
        this.modelRow.set_subtitle(`${name}\n${path}`);
        this.profileRow.set_subtitle(String(profile));
    }

    async _refreshService(announce = false) {
        if (this.refreshInFlight || this.actionInFlight)
            return;
        this.refreshInFlight = true;

        try {
            const output = await runCommand([
                'systemctl', '--user', 'show', SERVICE,
                '--property=ActiveState,SubState,MainPID,MemoryCurrent,ExecMainStatus,Result',
            ]);
            const service = parseProperties(output);
            this._updateProcessDetails(service);

            if (service.ActiveState === 'failed' || service.Result === 'failed') {
                this.healthFailureCount = 0;
                this._setServiceState('error', `Service failed with exit status ${service.ExecMainStatus || 'unknown'}.`);
            } else if (service.ActiveState === 'activating' || service.SubState === 'start') {
                this.healthFailureCount = 0;
                this._setServiceState('loading');
            } else if (service.ActiveState !== 'active') {
                this.healthFailureCount = 0;
                this._setServiceState('stopped');
            } else {
                await this._refreshHealth();
            }

            if (announce)
                this._toast('Service status refreshed');
        } catch (error) {
            this._setServiceState('error', `Unable to read the user service: ${error.message}`);
            if (announce)
                this._toast(`Refresh failed: ${error.message}`, 5);
        } finally {
            this.refreshInFlight = false;
        }
    }

    async _refreshHealth() {
        try {
            const message = Soup.Message.new('GET', HEALTH_URL);
            const body = await this.http.send_and_read_async(message, GLib.PRIORITY_DEFAULT, null);
            if (message.status_code < 200 || message.status_code >= 300)
                throw new Error(`Health endpoint returned HTTP ${message.status_code}`);
            const health = JSON.parse(decodeBytes(body.get_data()));
            this.healthFailureCount = 0;
            this._updateDashboardFromSettings(health);
            if (health.status === 'ready') {
                this._setServiceState('running');
                void this._refreshStats();
            } else if (health.status === 'loading') {
                this._setServiceState('loading', 'The model is loading into the GPU. This can take up to a minute.');
            } else {
                this._setServiceState('error', `Health endpoint reported “${health.status ?? 'unknown'}”.`);
            }
        } catch (error) {
            this.healthFailureCount += 1;
            if (this.healthFailureCount <= 60)
                this._setServiceState('loading', 'The service process is running and loading the model. This can take up to a minute.');
            else
                this._setServiceState('error', `The service is running but health checks keep failing: ${error.message}`);
        }
    }

    _resetStats() {
        this.throughputValue.set_label('No requests yet');
        this.tokensValue.set_label('—');
        this.latencyValue.set_label('—');
        this.requestsValue.set_label('0');
    }

    async _refreshStats() {
        try {
            const message = Soup.Message.new('GET', STATS_URL);
            const body = await this.http.send_and_read_async(message, GLib.PRIORITY_DEFAULT, null);
            if (message.status_code < 200 || message.status_code >= 300)
                return;
            const stats = JSON.parse(decodeBytes(body.get_data()));
            this.requestsValue.set_label(String(stats.total_requests ?? 0));
            const last = stats.last_request;
            if (!last) {
                this.throughputValue.set_label('No requests yet');
                this.tokensValue.set_label('—');
                this.latencyValue.set_label('—');
                return;
            }
            this.throughputValue.set_label(
                `${last.prefill_tokens_per_second} pp · ${last.decode_tokens_per_second} tg tok/s`);
            this.tokensValue.set_label(
                `${last.prompt_tokens} in · ${last.generated_tokens} out · ${last.total_tokens} total`);
            this.latencyValue.set_label(
                `${(last.ttft_ms / 1000).toFixed(2)} s to first token · ${last.generate_seconds} s total`);
        } catch (_error) {
            // Stats are best-effort; a transient failure must not disrupt the dashboard.
        }
    }

    _updateProcessDetails(service) {
        const pid = Number(service.MainPID);
        const active = service.ActiveState === 'active' && Number.isFinite(pid) && pid > 0;
        this.processValue.set_label(active ? `PID ${pid}` : 'Not running');
        this.processRow.set_subtitle(`${service.ActiveState ?? 'unknown'} · ${service.SubState ?? 'unknown'}`);
        this.memoryValue.set_label(formatBytes(service.MemoryCurrent));
    }

    _setServiceState(state, detail = null) {
        const metadata = STATE_META[state] ?? STATE_META.error;
        this.serviceState = state;
        this.stateIcon.set_from_icon_name(metadata.icon);
        this.stateLabel.set_label(metadata.label);
        this.stateDetail.set_label(detail ?? metadata.detail);
        this.statePill.set_label(metadata.label.toUpperCase());
        for (const name of Object.keys(STATE_META)) {
            this.stateIcon.remove_css_class(`state-${name}`);
            this.statePill.remove_css_class(`state-${name}`);
        }
        this.stateIcon.add_css_class(`state-${state}`);
        this.statePill.add_css_class(`state-${state}`);
        this.statePill.update_property(
            [Gtk.AccessibleProperty.LABEL, Gtk.AccessibleProperty.DESCRIPTION],
            [`Service status: ${metadata.label}`, detail ?? metadata.detail],
        );
        this._setActionSensitivity();
    }

    _setActionSensitivity() {
        const busy = this.actionInFlight;
        const active = this.serviceState === 'running' || this.serviceState === 'loading';
        this.startButton.set_sensitive(!busy && !active);
        this.stopButton.set_sensitive(!busy && active);
        this.restartButton.set_sensitive(!busy);
    }

    async _serviceAction(action) {
        if (this.actionInFlight)
            return;
        this.actionInFlight = true;
        this._setActionSensitivity();

        if (action === 'start' || action === 'restart')
            this._setServiceState('loading', action === 'start' ? 'Starting the service…' : 'Restarting the service…');

        try {
            await runCommand(['systemctl', '--user', action, SERVICE]);
            this._toast(action === 'stop' ? 'Service stopped' : `Service ${action === 'start' ? 'started' : 'restarted'}`);
            if (action === 'stop')
                this._setServiceState('stopped');
        } catch (error) {
            this._setServiceState('error', error.message);
            this._toast(`Unable to ${action} the service: ${error.message}`, 6);
        } finally {
            this.actionInFlight = false;
            this._setActionSensitivity();
            void this._refreshService();
        }
    }

    async _showLogs() {
        const toolbar = new Adw.ToolbarView();
        const header = new Adw.HeaderBar();
        const title = new Adw.WindowTitle({title: 'Service logs', subtitle: SERVICE});
        header.set_title_widget(title);

        const refresh = new Gtk.Button({
            icon_name: 'view-refresh-symbolic',
            tooltip_text: 'Refresh logs',
        });
        refresh.update_property([Gtk.AccessibleProperty.LABEL], ['Refresh logs']);
        header.pack_end(refresh);
        toolbar.add_top_bar(header);

        const buffer = new Gtk.TextBuffer();
        const text = new Gtk.TextView({
            buffer,
            editable: false,
            cursor_visible: false,
            monospace: true,
            left_margin: SPACE.md,
            right_margin: SPACE.md,
            top_margin: SPACE.md,
            bottom_margin: SPACE.md,
        });
        text.update_property(
            [Gtk.AccessibleProperty.LABEL, Gtk.AccessibleProperty.DESCRIPTION],
            ['Service logs', 'Recent local-model-server journal entries'],
        );
        const scroll = new Gtk.ScrolledWindow({child: text, vexpand: true, hexpand: true});
        toolbar.set_content(scroll);

        const dialog = new Adw.Dialog({
            content_width: 860,
            content_height: 580,
            child: toolbar,
        });

        const load = async () => {
            refresh.set_sensitive(false);
            buffer.set_text('Loading service logs…', -1);
            try {
                const output = await runCommand([
                    'journalctl', '--user', '--unit', SERVICE,
                    '--lines=250', '--no-pager', '--output=short-iso',
                ]);
                buffer.set_text(output.trim() || 'No journal entries are available yet.', -1);
            } catch (error) {
                buffer.set_text(`Unable to read service logs.\n\n${error.message}`, -1);
            } finally {
                refresh.set_sensitive(true);
            }
        };
        refresh.connect('clicked', () => void load());
        dialog.present(this);
        await load();
    }

    _toast(message, timeout = 3) {
        if (!this.toastOverlay)
            return;
        this.toastOverlay.add_toast(new Adw.Toast({title: message, timeout}));
    }
});

const ControlCenterApplication = GObject.registerClass(
class ControlCenterApplication extends Adw.Application {
    _init() {
        super._init({
            application_id: APP_ID,
            flags: Gio.ApplicationFlags.DEFAULT_FLAGS,
        });
    }

    vfunc_activate() {
        let window = this.active_window;
        if (!window) {
            loadStyles();
            window = new ControlCenterWindow(this);
        }
        window.present();
    }
});

function runSelfTest() {
    const schema = readJson(SCHEMA_PATH);
    assertSchema(schema);
    const settings = readJson(SETTINGS_PATH);
    const missing = Object.keys(schema).filter(key => !(key in settings));
    if (missing.length > 0)
        throw new Error(`Settings are missing schema fields: ${missing.join(', ')}`);

    for (const [key, definition] of Object.entries(schema)) {
        const error = validateSettingValue(settings[key], definition);
        if (error)
            throw new Error(`Current value for “${key}” is invalid: ${error}`);
    }

    const models = discoverModels(MODELS_ROOT, settings.model_dir, settings.model_name);
    const currentPath = canonicalPath(settings.model_dir);
    const currentModel = models.find(model => model.path === currentPath);
    if (!currentModel)
        throw new Error('Model discovery did not include the configured model export.');
    if (currentModel.apiName !== settings.model_name)
        throw new Error('Model discovery did not preserve the configured API model name.');
    if (!currentModel.complete || !isCompleteModelExport(currentModel.path))
        throw new Error('The configured model export is incomplete.');

    const numericField = Object.values(schema).find(definition =>
        definition.type === 'integer' && Number.isFinite(definition.maximum));
    if (!numericField || !validateSettingValue(numericField.maximum + 1, numericField))
        throw new Error('Numeric range validation did not reject an out-of-range value.');
    if (Gtk.AccessibleInvalidState.FALSE === undefined)
        throw new Error('GTK accessible invalid-state support is unavailable.');

    const testDirectory = GLib.build_filenamev([
        GLib.get_tmp_dir(),
        `local-model-control-${GLib.uuid_string_random()}`,
    ]);
    const testPath = GLib.build_filenamev([testDirectory, 'settings.json']);
    const testModelsRoot = GLib.build_filenamev([testDirectory, 'models']);
    const llmModelPath = GLib.build_filenamev([testModelsRoot, 'nanbeige-example-ov-int4']);
    const completeModelPath = GLib.build_filenamev([testModelsRoot, 'example-9b-ov-ir']);
    const incompleteModelPath = GLib.build_filenamev([testModelsRoot, 'incomplete-export']);
    const qwenModelPath = GLib.build_filenamev([testModelsRoot, 'qwen35-9b-ov-ir']);
    try {
        writeJsonAtomically(testPath, {revision: 1});
        writeJsonAtomically(testPath, {revision: 2});
        if (readJson(testPath).revision !== 2)
            throw new Error('Atomic replacement did not persist the replacement value.');

        for (const marker of MODEL_EXPORT_MARKERS)
            writeJsonAtomically(GLib.build_filenamev([completeModelPath, marker]), {test: true});
        writeJsonAtomically(GLib.build_filenamev([incompleteModelPath, 'config.json']), {test: true});
        const syntheticModels = discoverModels(testModelsRoot);
        if (syntheticModels.length !== 1 || syntheticModels[0].path !== canonicalPath(completeModelPath))
            throw new Error('Model discovery did not select only the complete synthetic export.');
        if (syntheticModels[0].apiName !== 'example-9b')
            throw new Error('Model discovery did not derive the expected API model name.');
        if (!preserveModelApiName(syntheticModels, completeModelPath, 'custom-api-name') ||
            syntheticModels[0].apiName !== 'custom-api-name')
            throw new Error('Saved custom API model names were not preserved in dropdown state.');
        for (const marker of MODEL_EXPORT_MARKERS)
            writeJsonAtomically(GLib.build_filenamev([qwenModelPath, marker]), {test: true});
        writeJsonAtomically(
            GLib.build_filenamev([qwenModelPath, 'config.json']),
            {model_type: 'qwen3_5'},
        );
        if (discoverModels(testModelsRoot).some(model => model.path === canonicalPath(qwenModelPath)))
            throw new Error('Qwen3.5 discovery accepted an export missing auxiliary vision IR files.');
        for (const marker of QWEN35_MODEL_MARKERS)
            writeJsonAtomically(GLib.build_filenamev([qwenModelPath, marker]), {test: true});
        if (!discoverModels(testModelsRoot).some(model => model.path === canonicalPath(qwenModelPath)))
            throw new Error('Qwen3.5 discovery rejected a complete export.');
        for (const marker of LLM_MODEL_MARKERS)
            writeJsonAtomically(GLib.build_filenamev([llmModelPath, marker]), {test: true});
        writeJsonAtomically(GLib.build_filenamev([llmModelPath, 'config.json']), {model_type: 'nanbeige'});
        if (!discoverModels(testModelsRoot).some(model => model.path === canonicalPath(llmModelPath)))
            throw new Error('Plain single-file LLM export discovery rejected a complete export.');
        const llmModel = discoverModels(testModelsRoot).find(model => model.path === canonicalPath(llmModelPath));
        if (!llmModel || llmModel.modelType !== 'nanbeige')
            throw new Error('Model discovery did not capture modelType for a plain LLM export.');
        if (!MODEL_DEFAULT_PROFILES[llmModel.modelType])
            throw new Error('No tuned default profile registered for a detected modelType.');
        const qwenModel = discoverModels(testModelsRoot, qwenModelPath, 'preserved-qwen-name').find(
            model => model.path === canonicalPath(qwenModelPath));
        if (!qwenModel || qwenModel.modelType !== 'qwen3_5' || !MODEL_DEFAULT_PROFILES[qwenModel.modelType])
            throw new Error('Model discovery did not capture modelType for a complete VLM export.');
        const modelsWithIncompleteCurrent = discoverModels(
            testModelsRoot,
            incompleteModelPath,
            'preserved-api-name',
        );
        const preserved = modelsWithIncompleteCurrent.find(
            model => model.path === canonicalPath(incompleteModelPath),
        );
        if (!preserved || preserved.complete || preserved.apiName !== 'preserved-api-name')
            throw new Error('Model discovery did not preserve an incomplete configured export.');
        const missingCurrentPath = GLib.build_filenamev([testDirectory, 'missing-model']);
        const missingCurrent = discoverModels(
            GLib.build_filenamev([testDirectory, 'missing-root']),
            missingCurrentPath,
            'missing-api-name',
        );
        if (missingCurrent.length !== 1 || missingCurrent[0].path !== canonicalPath(missingCurrentPath) || missingCurrent[0].complete)
            throw new Error('Model discovery did not preserve a missing configured export.');
    } finally {
        const testFile = Gio.File.new_for_path(testPath);
        if (testFile.query_exists(null))
            testFile.delete(null);
        for (const marker of MODEL_EXPORT_MARKERS) {
            const markerFile = Gio.File.new_for_path(GLib.build_filenamev([completeModelPath, marker]));
            if (markerFile.query_exists(null))
                markerFile.delete(null);
        }
        for (const marker of [...MODEL_EXPORT_MARKERS, ...QWEN35_MODEL_MARKERS]) {
            const markerFile = Gio.File.new_for_path(GLib.build_filenamev([qwenModelPath, marker]));
            if (markerFile.query_exists(null))
                markerFile.delete(null);
        }
        for (const marker of [...LLM_MODEL_MARKERS, 'config.json']) {
            const markerFile = Gio.File.new_for_path(GLib.build_filenamev([llmModelPath, marker]));
            if (markerFile.query_exists(null))
                markerFile.delete(null);
        }
        const incompleteMarker = Gio.File.new_for_path(GLib.build_filenamev([incompleteModelPath, 'config.json']));
        if (incompleteMarker.query_exists(null))
            incompleteMarker.delete(null);
        for (const directory of [completeModelPath, incompleteModelPath, qwenModelPath, llmModelPath, testModelsRoot]) {
            const directoryFile = Gio.File.new_for_path(directory);
            if (directoryFile.query_exists(null))
                directoryFile.delete(null);
        }
        const testDirectoryFile = Gio.File.new_for_path(testDirectory);
        if (testDirectoryFile.query_exists(null))
            testDirectoryFile.delete(null);
    }

    print(`OK: ${Object.keys(schema).length} described fields, ${models.length} detected model(s), validation, and atomic replacement.`);
}

if (ARGV.includes('--self-test')) {
    try {
        runSelfTest();
    } catch (error) {
        console.error(`Self-test failed: ${error.message}`);
        throw error;
    }
} else {
    const application = new ControlCenterApplication();
    application.run(ARGV);
}

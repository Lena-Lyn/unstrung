import type {
  AnalogInputSource,
  BranchKind,
  ControlMode,
  Difficulty,
  InstrumentCategory,
  Locale,
  PieceSource,
  StepAdvancementMode,
  TypingSubMode,
  VocalSynthMode,
} from '../types/protocol';

export type WikiTabId =
  | 'core'
  | 'conductor'
  | 'typing'
  | 'alien_rack'
  | 'compute'
  | 'troubleshoot';

export interface WikiTypingRow {
  action: string;
  detail: string;
  effect: string;
}

export interface WikiFaqItem {
  q: string;
  a: string;
}

export interface WikiDoc {
  title: string;
  subtitle: string;
  tabs: Record<WikiTabId, string>;
  statusStrip: {
    audioEngine: string;
    connected: string;
    disconnected: string;
    hidReady: string;
    hidWindowOnly: string;
    currentMode: string;
    s1Status: string;
  };
  actions: {
    label: string;
    switchFree: string;
    switchTyping: string;
    toggleStage: string;
    openSettings: string;
  };
  core: {
    archTitle: string;
    archSummary: string;
    archBullets: string[];
    stepsTitle: string;
    steps: Array<{ num: string; title: string; body: string }>;
  };
  conductor: {
    title: string;
    bullets: string[];
    peripherals: Array<{ title: string; body: string }>;
  };
  typing: {
    subModesTitle: string;
    subModes: Array<{ title: string; body: string }>;
    imeTitle: string;
    imeBody: string;
    tableTitle: string;
    tableCols: [string, string, string];
    rows: WikiTypingRow[];
  };
  alienRack: {
    alienTitle: string;
    alienItems: Array<{ label: string; desc: string }>;
    rackTitle: string;
    rackBullets: string[];
  };
  compute: {
    marwTitle: string;
    marwBullets: string[];
    hummingTitle: string;
    hummingBullets: string[];
  };
  troubleshoot: {
    faqTitle: string;
    faqs: WikiFaqItem[];
    metricsTitle: string;
    metrics: Array<{ label: string; value: string }>;
  };
}

export interface TranslationDict {
  app: {
    brandTitle: string;
    brandSub: string;
    noPieceSelected: string;
    measureProgress: string;
    bpmUnit: string;
  };
  common: {
    loading: string;
    save: string;
    cancel: string;
    delete: string;
    confirmDelete: string;
    rename: string;
    edit: string;
    close: string;
    refresh: string;
    apply: string;
    reset: string;
    import: string;
    export: string;
    upload: string;
    loadOntoStage: string;
    exportAudioM4a: string;
    exportAudioWav: string;
    renderingAudio: string;
    saveAudioForFriends: string;
    active: string;
    available: string;
    unavailable: string;
    configured: string;
    notConfigured: string;
    none: string;
    yes: string;
    no: string;
    openSettings: string;
    dismiss: string;
    secondsShort: string;
    msShort: string;
    usShort: string;
  };
  modes: Record<ControlMode, string>;
  modeTooltips: Record<ControlMode, string>;
  advancements: Record<StepAdvancementMode, string>;
  advancementTooltips: Record<StepAdvancementMode, string>;
  typingSubModes: Record<TypingSubMode, string>;
  branches: Record<BranchKind, string>;
  difficulties: Record<Difficulty, string>;
  sources: Record<PieceSource, string>;
  vocalModes: Record<VocalSynthMode, string>;
  categories: Record<InstrumentCategory, string>;
  topbar: {
    pieceSelectLabel: string;
    play: string;
    pause: string;
    reset: string;
    modeLabel: string;
    advancementLabel: string;
    record: string;
    stopRecord: string;
    replay: string;
    clearRecord: string;
    exportMidi: string;
    exportJson: string;
    importJson: string;
    exportUnstrungAct: string;
    importUnstrungAct: string;
    viewAlien: string;
    viewPiano: string;
    cameraLabel: string;
    backdropLabel: string;
    ribbonsToggle: string;
    loadGlb: string;
    resetGlb: string;
    stageMode: string;
    exitStageMode: string;
    stageModeHint: string;
    instrumentStripHint: string;
    noInstrumentsLoaded: string;
    wsConnected: string;
    wsConnecting: string;
    wsReconnecting: string;
    wsDisconnected: string;
    voices: string;
    latency: string;
    gateOpen: string;
    gateClosed: string;
    llmLabel: string;
    gpuLabel: string;
    s1Llm: string;
    s1Rules: string;
    s1Err: string;
    s1Tooltip: string;
    s1ErrTooltip: string;
    closeLid: string;
    closeLidHint: string;
  };
  concert: {
    humBtn: string;
    humTooltip: string;
    workbenchBtn: string;
    workbenchTooltip: string;
    showcasePlay: string;
    showcasePause: string;
    selectPieceTitle: string;
    soundbanksTitle: string;
    soundbanksHint: string;
    alertsTitle: string;
    forceMeterLabel: string;
    layeredBadge: string;
  };
  quickHum: {
    title: string;
    listening: string;
    minHint: string;
    finishBtn: string;
    uploadWavBtn: string;
    stoppingStatus: string;
    transcribingStatus: string;
    arrangingStatus: string;
    notesUnit: string;
    readySuffix: string;
    retryBtn: string;
    captureTimeoutErr: string;
  };
  typingBar: {
    title: string;
    subModeLabel: string;
    placeholder: string;
    imeActive: string;
    composingLlm: string;
    autoTriggeredLabel: string;
    composeNowBtn: string;
    muteBtn: string;
    dwellHint: string;
    saveAudioForFriends: string;
  };
  drawerTabs: {
    repertoire: string;
    humming: string;
    lab: string;
    feel: string;
    settings: string;
    wiki: string;
  };
  performanceStrip: {
    expand: string;
    collapse: string;
    rowColorLabel: string;
    rowColorOpen: string;
    rowColorScore: string;
    rowColorRich: string;
    octaveShiftLabel: string;
    rapidAccompLabel: string;
    globalHidLabel: string;
    globalHidOn: string;
    globalHidOff: string;
    tensionLabel: string;
    causalNoteEmpty: string;
    sectionDefault: string;
  };
  cameras: {
    concert_3q: string;
    overhead_88: string;
    hands_closeup: string;
    side_hammers: string;
  };
  backdrops: {
    concert_dark: string;
    studio_warm: string;
    transparent: string;
    chroma_green: string;
  };
  drawers: {
    repertoire: string;
    humming: string;
    lab: string;
    feel: string;
    settings: string;
    wiki: string;
  };
  banners: {
    backendOfflineTitle: string;
    bluetoothWarnTitle: string;
    bluetoothWarnHint: string;
    soundbankErrorTitle: string;
    noSoundbankTitle: string;
    noSoundbankHint: string;
    customModelLoaded: string;
    customModelFallback: string;
  };
  errors: Record<
    string,
    {
      title: string;
      defaultHint: string;
    }
  >;
  repertoire: {
    title: string;
    searchPlaceholder: string;
    allDifficulties: string;
    allSources: string;
    allTags: string;
    favoritesOnly: string;
    importMidi: string;
    importJson: string;
    emptyList: string;
    favoriteBtn: string;
    exportAudioBtn: string;
    exportingAudioBtn: string;
    exportAudioTooltip: string;
    exportActiveM4a: string;
    exportActiveWav: string;
    measuresUnit: string;
    tagsLabel: string;
    tagsPlaceholder: string;
    descriptionLabel: string;
    versionsTitle: string;
    snapshotLabelPlaceholder: string;
    saveSnapshot: string;
    restoreSnapshot: string;
    noVersions: string;
    coachTitle: string;
    analyzeBtn: string;
    refreshAnalysisBtn: string;
    coachOverview: string;
    coachKeyHarmony: string;
    coachTechFocus: string;
    coachPracticeSteps: string;
    coachSections: string;
    jumpToMeasure: string;
    loopSection: string;
    stopLoop: string;
    loopingBadge: string;
    targetEnergy: string;
    generatedBy: string;
    noAnalysisYet: string;
  };
  humming: {
    title: string;
    captureTitle: string;
    startMic: string;
    stopMic: string;
    discardMic: string;
    uploadWav: string;
    transcribeBtn: string;
    windowHint: string;
    durationLabel: string;
    rmsLabel: string;
    pitchLabel: string;
    transcriptionTitle: string;
    backendUsed: string;
    detectedBpm: string;
    detectedKey: string;
    noteCount: string;
    pianoRollTitle: string;
    storyboardTitle: string;
    styleFingerprintLabel: string;
    noStyleOption: string;
    promptLabel: string;
    promptPlaceholder: string;
    pieceTitleLabel: string;
    pieceTitlePlaceholder: string;
    generateStoryboard: string;
    sectionPlanTitle: string;
    barsUnit: string;
    energyLabel: string;
    instrumentsLabel: string;
    saveAudioForFriends: string;
  };
  lab: {
    title: string;
    tabSeparation: string;
    tabStyle: string;
    tabVocal: string;
    sepDescription: string;
    sepFileLabel: string;
    sepTitlePlaceholder: string;
    sepRunBtn: string;
    sepResultTitle: string;
    sepStems: string;
    sepEvents: string;
    styleNameLabel: string;
    styleNamePlaceholder: string;
    styleFilesLabel: string;
    styleLearnBtn: string;
    styleListTitle: string;
    styleOnsetChart: string;
    styleVelocityChart: string;
    styleHarmonicTrans: string;
    styleVoicings: string;
    styleSyncopation: string;
    stylePolyphony: string;
    styleAvgBpm: string;
    styleRegisters: string;
    vocalDescSvs: string;
    vocalDescSvc: string;
    vocalDescRef: string;
    vocalNonSymbolicWarn: string;
    vocalLyricsLabel: string;
    vocalLyricsPlaceholder: string;
    vocalPromptLabel: string;
    vocalPromptPlaceholder: string;
    vocalBpmLabel: string;
    vocalVoiceBankLabel: string;
    vocalNotesJsonLabel: string;
    vocalUseHummingNotes: string;
    vocalSourceAudioLabel: string;
    vocalRefAudioLabel: string;
    vocalSynthesizeBtn: string;
    vocalResultTitle: string;
    vocalSymbolicBadge: string;
    vocalNonSymbolicBadge: string;
  };
  feel: {
    title: string;
    phraseParamsTitle: string;
    minStepGuardMs: string;
    elasticQuantizeStrength: string;
    phraseArcDepth: string;
    melodyLift: string;
    velocityMin: string;
    velocityMax: string;
    phraseFlowBeats: string;
    typingSustainHoldSec: string;
    typingFadeOutSec: string;
    antiMispressMs: string;
    antiMispressMm: string;
    zeroInputHardGate: string;
    rapidTapToAccompaniment: string;
    rowChordColorShift: string;
    rightHandOctaveDrift: string;
    globalKeyboardCapture: string;
    globalHidActiveBadge: string;
    globalHidPermissionHint: string;
    broadcastDelayMs: string;
    micBreathEnabled: string;
    mouseBatonEnabled: string;
    recordingTitle: string;
    exportRecordingM4a: string;
    exportRecordingWav: string;
    exportRecordingTooltip: string;
    mixerTitle: string;
    mixerSolo: string;
    mixerResetAll: string;
    instruments: {
      piano: string;
      strings: string;
      erhu: string;
      guzheng: string;
      clarinet: string;
    };
    branchTitle: string;
    vampHold: string;
    typingTitle: string;
    typingInputPlaceholder: string;
    typingSendCompose: string;
    saveLlmAudioForFriends: string;
    llmComposeSavedBadge: string;
    typingWpm: string;
    typingPhase: string;
    typingSteps: string;
    typingTail: string;
    typingAutoBranch: string;
    marwTitle: string;
    marwProfileLabel: string;
    marwResidualTitle: string;
    marwCalibrateBtn: string;
    marwGuidedBtn: string;
    marwGuidedStopBtn: string;
    marwGuidedSubmitEarlyBtn: string;
    marwGuidedProgress: string;
    marwGuidedPrompt: string;
    marwGuidedDone: string;
    marwDpoBtn: string;
    marwDpoNeedTakes: string;
    marwDpoTakesBadge: string;
    marwSnapshotsTitle: string;
    marwVersionCol: string;
    marwLossCol: string;
    marwTrainSecCol: string;
    marwStatusCol: string;
    marwRollbackBtn: string;
    marwValidatorPassed: string;
    marwValidatorFailed: string;
  };
  settings: {
    title: string;
    backendTitle: string;
    backendUrlLabel: string;
    backendUrlPlaceholder: string;
    reconnectWs: string;
    audioTitle: string;
    outputDeviceLabel: string;
    inputDeviceLabel: string;
    sampleRateLabel: string;
    bufferFramesLabel: string;
    mlockSamplesLabel: string;
    reverbMixLabel: string;
    applyAudioBtn: string;
    soundbanksTitle: string;
    reloadSoundbanksBtn: string;
    addSoundbankBtn: string;
    sbChannel: string;
    sbInstrument: string;
    sbName: string;
    sbFormat: string;
    sbPath: string;
    sbProgram: string;
    sbZones: string;
    sbMemory: string;
    sbStatus: string;
    llmTitle: string;
    llmModeLabel: string;
    llmModeDisabled: string;
    llmModeOpenai: string;
    llmEndpointLabel: string;
    llmPresetOllama: string;
    llmPresetLmStudio: string;
    llmPresetLocalOpenai: string;
    llmEndpointHint: string;
    llmModelLabel: string;
    llmApiKeyLabel: string;
    llmApiKeyEnvLabel: string;
    llmTimeoutLabel: string;
    llmDisableThinkingLabel: string;
    llmProbeBtn: string;
    llmProbeBusy: string;
    llmModelsAvailable: string;
    llmModelFilterPlaceholder: string;
    llmFilterAll: string;
    llmFilterLoaded: string;
    llmLoadedBadge: string;
    llmActiveBadge: string;
    gpuTitle: string;
    gpuEndpointLabel: string;
    gpuApiKeyLabel: string;
    gpuApiKeyEnvLabel: string;
    gpuTimeoutLabel: string;
    gpuProbeBtn: string;
    gpuDeviceLabel: string;
    gpuMatrixTitle: string;
    stageModelTitle: string;
    stageModelDesc: string;
    hardwareTitle: string;
    hardwareRescanBtn: string;
    hardwareUdpLabel: string;
    hardwareBinaryCount: string;
    hardwareOscCount: string;
    hardwareForceTouchLabel: string;
    hardwareForceTouchActive: string;
    hardwareForceTouchSupported: string;
    hardwareForceTouchUnsupported: string;
    hardwarePressureMeter: string;
    hardwareBendMeter: string;
    hardwarePedalMeter: string;
    hardwareEmptyDevices: string;
    hardwareSourceLabels: Record<AnalogInputSource, string>;
    saveAllConfigBtn: string;
    savedOk: string;
    localeLabel: string;
  };
  wiki: WikiDoc;
}

export interface I18nContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  t: TranslationDict;
}

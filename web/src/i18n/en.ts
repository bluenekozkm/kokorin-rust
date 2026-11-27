/**
 * English copy — the structural source of truth for every namespace.
 * `vi.ts` must match this shape exactly (enforced via the exported Dict type).
 * Namespaces: common, playground, job, library.
 *
 * Playground form note: example prompts stay in English in BOTH languages —
 * the model expects English instructions.
 */
export const en = {
  common: {
    appName: "Kokorin Playground",
    subtitle: "Qwen-Image-2.1",
    themeToggle: "Toggle theme",
    languageToggle: "Switch language",
    connected: "Server connected",
    connecting: "Connecting to server…",
    offline: "Server unreachable",
    busy: "Busy",
    idle: "Idle",
    loading: "Loading…",
    retry: "Retry",
    on: "on",
    off: "off",
    tabPlayground: "Playground",
    tabLibrary: "Library",
    footer:
      "Local-only tool — the kokorin server binds 127.0.0.1 and never leaves this machine.",
    unexpectedError: "Unexpected error",
  },
  playground: {
    title: "Playground",
    statusTitle: "Server status",
    backend: "Backend",
    decode: "Decode",
    steps: "Steps",
    resolution: "Resolution",
    previewCadence: "Preview cadence",
    kvCache: "KV cache",
    models: "Models",
    loras: "LoRAs",

    // Form shell
    formTitle: "Generate an image",
    formDescription:
      "References + prompt + parameters. The request is validated locally with exactly the server's rules before it is sent.",

    // Reference uploader
    refsTitle: "Reference images",
    refsCount: "{{count}} / {{max}}",
    refsHint:
      "References keep the subject and style consistent. Upload order matters — the model hashes them in strip order, so use the arrows to reorder. Changing an image or the prompt forces a re-encode; a cache hit is near-instant. Up to {{max}} images (PNG, JPEG, WebP).",
    refsDropHint: "Drag & drop, paste (Ctrl+V), or click to choose images.",
    refsClearAll: "Remove all",
    refsRemove: "Remove {{name}}",
    refsMoveLeft: "Move {{name}} left (earlier for the model)",
    refsMoveRight: "Move {{name}} right (later for the model)",
    refsPosition: "Reference {{index}}",
    refsTypeRejected:
      "Skipped {{name}}: only PNG, JPEG, or WebP images are accepted.",
    refsFull: "Reference limit reached ({{max}}) — skipped {{rejected}} file(s).",

    // Prompt editor
    promptTitle: "Prompt",
    promptHint:
      "The model understands English best. Write an instruction describing the change to make.",
    promptPlaceholder:
      "e.g. the same character jumping joyfully in mid-air, keep the exact same outfit, anime style",
    promptCharCount: "{{count}} / {{max}}",
    examplesTitle: "Example instructions",
    example1:
      "The same character jumping joyfully in mid-air, keep the exact same outfit, anime style",
    example2:
      "Change the background to a sunset beach, keep the character exactly the same",
    example3:
      "Turn this into a hand-drawn Ghibli-style illustration, keep pose and composition",
    example4: "Make the character wink and smile, keep everything else identical",
    example5:
      "Add a red scarf matching the reference art style, same face and hair",

    // Quick presets
    presetsTitle: "Quick presets",
    quickPreset: {
      fast: "Fast",
      standard: "Standard",
      landscape: "Landscape",
      square: "Square",
      quality: "Quality",
    },
    quickPresetUnit: "steps",

    // Size fields
    sizeTitle: "Size",
    sizePreset: {
      tall: "Portrait standard",
      wide: "Landscape",
      square: "Square large",
      small: "Square small",
      custom: "Custom",
    },
    widthLabel: "Width (px)",
    heightLabel: "Height (px)",
    stepsHint:
      "Reference speed: ~1.4–1.5 s per step; 40 steps ≈ 57–60 s at 832×1216.",

    // Seed
    seedLabel: "Seed",
    seedRandom: "Random each run",
    seedRandomHint:
      "When on, the form omits the seed — the server picks one and reports the value it actually used.",
    seedFixedHint:
      "Fixed seed reproduces the same image with the same prompt and references.",
    seedDice: "Roll a random seed",
    seedUsed: "Seed used: {{seed}}",

    // Advanced panel
    advancedTitle: "Advanced",
    cfgLabel: "CFG (true_cfg_scale)",
    cfgTextHint:
      "Guidance scale for text-to-image and image-to-image (1.0 = unguided; > 1.0 requires a negative prompt).",
    negativeLabel: "Negative prompt",
    negativeInertHint:
      "Used for Classifier-Free Guidance in text-to-image and image-to-image when CFG > 1.0 (ignored at CFG 1.0).",
    negativePlaceholder: "blurry, lowres, extra fingers…",
    previewEveryLabel: "Live previews",
    previewDefault: "Follow server ({{value}})",
    previewOff: "Off",
    previewStep1: "Every step",
    previewStep5: "Every 5 steps",
    previewStep10: "Every 10 steps",
    requestPreviewTitle: "Request JSON to be sent",
    requestRefsNone: "No reference images attached.",
    requestRefItem: "{{index}}. {{name}} ({{size}})",

    // Generate bar
    generate: "Generate",
    generating: "Submitting…",
    busyHint:
      "The server is busy with another job — wait for it to finish or cancel it.",
    fixErrorsToast: "The form still has errors — fix the marked fields first.",
    generateAccepted: "Job accepted — running with seed {{seed}}.",
    generateFailed: "Could not submit: {{message}}",

    // Field errors (mirror of the server messages)
    err: {
      promptRequired: "The prompt must not be empty.",
      promptTooLong: "The prompt exceeds {{max}} bytes (currently {{count}}).",
      refsTooMany: "At most {{max}} reference images allowed (currently {{count}}).",
      widthRange: "Width must be between {{min}} and {{max}} px.",
      widthMultiple: "Width must be a multiple of {{multiple}} px.",
      heightRange: "Height must be between {{min}} and {{max}} px.",
      heightMultiple: "Height must be a multiple of {{multiple}} px.",
      stepsInteger: "Steps must be a whole number.",
      stepsRange: "Steps must be between {{min}} and {{max}}.",
      seedInteger: "The seed must be a whole number.",
      seedRange: "The seed must be between 0 and {{max}}.",
      cfgRange: "CFG must be between {{min}} and {{max}}.",
      negativeRequired:
        "A non-empty negative prompt is required when CFG > 1.0.",
      previewEveryInteger: "The preview cadence must be a whole number.",
      previewEveryRange:
        "The preview cadence must be between {{min}} and {{max}} (0 = off).",
    },
  },
  job: {
    title: "Current job",
    noJob: "No job yet — the server reports idle.",
    stepProgress: "Step {{step}} / {{total}}",
    preparing: "Preparing…",
    phase: "Phase",
    seed: "Seed",
    cancel: "Cancel job",
    cancelSent: "Cancellation requested — the job winds down cooperatively.",
    cancelFailed: "Cancellation failed: {{message}}",
    etaRemaining: "≈ {{time}} remaining",
    etaPending: "Estimating…",
    errorCaption: "Server error",
    loadFailed: "Could not load job status: {{message}}",
    previewStep: "Preview step {{step}}",
    previewWaiting: "No preview yet — it appears at the configured cadence.",
    previewNone: "No preview",
    previewEarlyHint:
      "Early previews look noisy or blurry — normal for center-crop latent decodes.",
    dismissHint: "Dismiss hint",
    resultTitle: "Result",
    openFullSize: "Open full size",
    stepsCount: "{{count}} steps",
    refsCaption: "References ({{count}})",
    refPosition: "Reference {{index}}",
    previewGallery: "Per-step previews ({{count}})",
    previewThumb: "Preview {{index}}",
    reproduce: "Reproduce",
    reproduced:
      "Copied the job parameters into the form. Reference images already staged are left as-is.",
    historyTitle: "History",
    historyRowHint: "Copy this job's parameters into the form",
    historyEmpty: "No finished jobs yet.",
    historyEmptyHint:
      "Settled jobs (done, cancelled, failed) appear here, newest first — click a row to copy its parameters into the form.",
    historyParams: "seed {{seed}} · {{steps}} steps · {{width}}×{{height}}",
    historyLoadFailed: "Could not load history: {{message}}",
    timeRelative: {
      justNow: "just now",
      minutesAgo: "{{count}} min ago",
      hoursAgo: "{{count}} h ago",
      daysAgo: "{{count}} d ago",
    },
    statuses: {
      idle: "Idle",
      queued: "Queued",
      encoding: "Encoding",
      running: "Running",
      decoding: "Decoding",
      saving: "Saving",
      done: "Done",
      cancelled: "Cancelled",
      failed: "Failed",
    },
    phases: {
      embed: "Embedding",
      denoise: "Denoising",
      decode: "Decoding",
      save: "Saving",
    },
  },
  library: {
    title: "Library",
    empty: "No completed generations yet.",
    emptyHint:
      "Finished jobs whose output PNG still exists on disk appear here, newest first.",
    downloadAll: "Download all (.zip)",
    downloadAllHint: "Zips every generated image still on disk into one archive.",
    refresh: "Refresh the library",
    showMore: "Show more ({{count}} remaining)",
    openViewer: "View this image",
    seedValue: "seed {{seed}}",
    items: "{{count}} images",
    loadFailed: "Could not load the library: {{message}}",
    imageMissing: "Image unavailable — the file may have been cleaned from disk.",
    copyPrompt: "Copy prompt",
    copiedPrompt: "Prompt copied.",
    copyFailed: "Could not copy the prompt.",
    downloadImage: "Download image",
    close: "Close",
    prevImage: "Previous image",
    nextImage: "Next image",
    position: "{{index}} / {{count}}",
  },
} as const

/** Key structure with values widened to string: the contract `vi.ts` must
 * satisfy and the shape i18next (`resources.d.ts`) is typed against. */
type Widen<T> = { [K in keyof T]: T[K] extends string ? string : Widen<T[K]> }

export type Dict = Widen<typeof en>

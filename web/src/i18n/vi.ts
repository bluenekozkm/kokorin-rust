import type { Dict } from "./en"

/**
 * Tiếng Việt (xưng bạn) — shape-checked against `en.ts` via Dict.
 * Lối viết: kỹ thuật, đo đạc, không phóng đại. Prompt ví dụ giữ tiếng Anh
 * ở cả hai ngôn ngữ vì mô hình hiểu tiếng Anh tốt nhất.
 */
export const vi: Dict = {
  common: {
    appName: "Kokorin Playground",
    subtitle: "Qwen-Image-2.1",
    themeToggle: "Đổi giao diện sáng/tối",
    languageToggle: "Đổi ngôn ngữ",
    connected: "Đã kết nối máy chủ",
    connecting: "Đang kết nối máy chủ…",
    offline: "Không kết nối được máy chủ",
    busy: "Đang bận",
    idle: "Nhàn rỗi",
    loading: "Đang tải…",
    retry: "Thử lại",
    on: "bật",
    off: "tắt",
    tabPlayground: "Khu thử nghiệm",
    tabLibrary: "Thư viện",
    footer:
      "Công cụ chạy cục bộ — máy chủ kokorin chỉ lắng nghe trên 127.0.0.1, không rời khỏi máy của bạn.",
    unexpectedError: "Lỗi không mong muốn",
  },
  playground: {
    title: "Khu thử nghiệm",
    statusTitle: "Trạng thái máy chủ",
    backend: "Backend",
    decode: "Giải mã",
    steps: "Số bước",
    resolution: "Độ phân giải",
    previewCadence: "Tần suất xem trước",
    kvCache: "KV cache",
    models: "Mô hình",
    loras: "LoRA",

    // Khung form
    formTitle: "Tạo ảnh",
    formDescription:
      "Ảnh tham chiếu + prompt + tham số. Form tự kiểm tra bằng đúng luật của server trước khi gửi.",

    // Ảnh tham chiếu
    refsTitle: "Ảnh tham chiếu",
    refsCount: "{{count}} / {{max}}",
    refsHint:
      "Ảnh tham chiếu giúp giữ nhân vật và phong cách. Thứ tự upload quan trọng — mô hình băm ảnh theo thứ tự trong dải, dùng nút mũi tên để đổi chỗ. Đổi ảnh hoặc prompt sẽ phải mã hóa lại; nếu trúng cache nhúng thì gần như ngay lập tức. Tối đa {{max}} ảnh (PNG, JPEG, WebP).",
    refsDropHint: "Kéo–thả, dán (Ctrl+V) hoặc bấm để chọn ảnh.",
    refsClearAll: "Bỏ tất cả",
    refsRemove: "Bỏ {{name}}",
    refsMoveLeft: "Chuyển {{name}} sang trái (gửi trước hơn)",
    refsMoveRight: "Chuyển {{name}} sang phải (gửi sau hơn)",
    refsPosition: "Ảnh tham chiếu {{index}}",
    refsTypeRejected:
      "Bỏ qua {{name}}: chỉ nhận ảnh PNG, JPEG hoặc WebP.",
    refsFull:
      "Đã đạt giới hạn {{max}} ảnh tham chiếu — bỏ qua {{rejected}} file.",

    // Prompt
    promptTitle: "Prompt",
    promptHint:
      "Mô hình hiểu tiếng Anh tốt nhất. Hãy viết dạng câu lệnh mô tả thay đổi bạn muốn.",
    promptPlaceholder:
      "VD: the same character jumping joyfully in mid-air, keep the exact same outfit, anime style",
    promptCharCount: "{{count}} / {{max}}",
    examplesTitle: "Ví dụ câu lệnh",
    example1:
      "The same character jumping joyfully in mid-air, keep the exact same outfit, anime style",
    example2:
      "Change the background to a sunset beach, keep the character exactly the same",
    example3:
      "Turn this into a hand-drawn Ghibli-style illustration, keep pose and composition",
    example4: "Make the character wink and smile, keep everything else identical",
    example5:
      "Add a red scarf matching the reference art style, same face and hair",

    // Cấu hình nhanh
    presetsTitle: "Cấu hình nhanh",
    quickPreset: {
      fast: "Nhanh",
      standard: "Chuẩn",
      landscape: "Ngang",
      square: "Vuông",
      quality: "Chất lượng",
    },
    quickPresetUnit: "bước",

    // Kích thước
    sizeTitle: "Kích thước",
    sizePreset: {
      tall: "Dọc chuẩn",
      wide: "Ngang",
      square: "Vuông lớn",
      small: "Vuông nhỏ",
      custom: "Tuỳ chọn",
    },
    widthLabel: "Rộng (px)",
    heightLabel: "Cao (px)",
    stepsHint:
      "Tốc độ tham chiếu: ~1,4–1,5 giây mỗi bước; 40 bước ≈ 57–60 giây ở 832×1216.",

    // Seed
    seedLabel: "Seed",
    seedRandom: "Ngẫu nhiên mỗi lần",
    seedRandomHint:
      "Khi bật, form không gửi seed — server tự chọn và báo lại seed thực tế đã dùng.",
    seedFixedHint:
      "Cố định seed để chạy lại đúng ảnh đó với cùng prompt và ảnh tham chiếu.",
    seedDice: "Quay một seed ngẫu nhiên",
    seedUsed: "Seed đã dùng: {{seed}}",

    // Panel nâng cao
    advancedTitle: "Nâng cao",
    cfgLabel: "CFG (true_cfg_scale)",
    cfgTextHint:
      "Hệ số hướng dẫn cho text-to-image và image-to-image (1.0 = không hướng dẫn; > 1.0 yêu cầu negative prompt).",
    negativeLabel: "Negative prompt",
    negativeInertHint:
      "Dùng cho Classifier-Free Guidance ở text-to-image và image-to-image khi CFG > 1.0 (bị bỏ qua khi CFG = 1.0).",
    negativePlaceholder: "mờ, lowres, thừa ngón tay…",
    previewEveryLabel: "Xem trước khi chạy",
    previewDefault: "Theo máy chủ ({{value}})",
    previewOff: "Tắt",
    previewStep1: "Mỗi bước",
    previewStep5: "Mỗi 5 bước",
    previewStep10: "Mỗi 10 bước",
    requestPreviewTitle: "JSON yêu cầu sẽ gửi",
    requestRefsNone: "Không có ảnh tham chiếu nào đính kèm.",
    requestRefItem: "{{index}}. {{name}} ({{size}})",

    // Dải nút tạo ảnh
    generate: "Tạo ảnh",
    generating: "Đang gửi…",
    busyHint:
      "Server đang bận với job khác — chờ job xong hoặc hủy job đó.",
    fixErrorsToast: "Form còn lỗi — hãy sửa các trường được đánh dấu trước khi gửi.",
    generateAccepted: "Đã nhận job — chạy với seed {{seed}}.",
    generateFailed: "Không gửi được: {{message}}",

    // Lỗi từng trường (sao chép đúng thông điệp của server)
    err: {
      promptRequired: "Prompt không được để trống.",
      promptTooLong: "Prompt vượt quá {{max}} byte (hiện có {{count}}).",
      refsTooMany: "Tối đa {{max}} ảnh tham chiếu (hiện có {{count}}).",
      widthRange: "Rộng phải nằm trong {{min}}–{{max}} px.",
      widthMultiple: "Rộng phải là bội số của {{multiple}} px.",
      heightRange: "Cao phải nằm trong {{min}}–{{max}} px.",
      heightMultiple: "Cao phải là bội số của {{multiple}} px.",
      stepsInteger: "Số bước phải là số nguyên.",
      stepsRange: "Số bước phải nằm trong {{min}}–{{max}}.",
      seedInteger: "Seed phải là số nguyên.",
      seedRange: "Seed phải nằm trong 0–{{max}}.",
      cfgRange: "CFG phải nằm trong {{min}}–{{max}}.",
      negativeRequired:
        "Cần có negative prompt khác rỗng khi CFG > 1.0.",
      previewEveryInteger: "Tần suất xem trước phải là số nguyên.",
      previewEveryRange:
        "Tần suất xem trước phải nằm trong {{min}}–{{max}} (0 = tắt).",
    },
  },
  job: {
    title: "Công việc hiện tại",
    noJob: "Chưa có công việc nào — máy chủ đang nhàn rỗi.",
    stepProgress: "Bước {{step}} / {{total}}",
    preparing: "Đang chuẩn bị…",
    phase: "Giai đoạn",
    seed: "Seed",
    cancel: "Hủy công việc",
    cancelSent: "Đã gửi yêu cầu hủy — công việc sẽ dừng theo cơ chế hợp tác.",
    cancelFailed: "Hủy thất bại: {{message}}",
    etaRemaining: "≈ {{time}} còn lại",
    etaPending: "Đang ước lượng…",
    errorCaption: "Lỗi từ máy chủ",
    loadFailed: "Không tải được trạng thái công việc: {{message}}",
    previewStep: "Xem trước bước {{step}}",
    previewWaiting:
      "Chưa có xem trước — ảnh sẽ xuất hiện theo tần suất đã đặt.",
    previewNone: "Chưa có xem trước",
    previewEarlyHint:
      "Các bước đầu nhìn nhiễu/mờ — bình thường với ảnh ghép trung tâm từ latent.",
    dismissHint: "Ẩn gợi ý",
    resultTitle: "Kết quả",
    openFullSize: "Xem ảnh gốc",
    stepsCount: "{{count}} bước",
    refsCaption: "Ảnh tham chiếu ({{count}})",
    refPosition: "Ảnh tham chiếu {{index}}",
    previewGallery: "Xem trước từng bước ({{count}})",
    previewThumb: "Xem trước {{index}}",
    reproduce: "Tái lập",
    reproduced:
      "Đã copy tham số của công việc vào form. Refs đang có được giữ nguyên.",
    historyTitle: "Lịch sử",
    historyRowHint: "Copy tham số của công việc này vào form",
    historyEmpty: "Chưa có công việc nào kết thúc.",
    historyEmptyHint:
      "Các công việc đã kết thúc (hoàn tất, đã hủy, thất bại) sẽ xuất hiện ở đây, mới nhất lên đầu — bấm vào một dòng để copy tham số vào form.",
    historyParams: "seed {{seed}} · {{steps}} bước · {{width}}×{{height}}",
    historyLoadFailed: "Không tải được lịch sử: {{message}}",
    timeRelative: {
      justNow: "vừa xong",
      minutesAgo: "{{count}} phút trước",
      hoursAgo: "{{count}} giờ trước",
      daysAgo: "{{count}} ngày trước",
    },
    statuses: {
      idle: "Nhàn rỗi",
      queued: "Đang chờ",
      encoding: "Đang mã hóa",
      running: "Đang chạy",
      decoding: "Đang giải mã",
      saving: "Đang lưu",
      done: "Hoàn tất",
      cancelled: "Đã hủy",
      failed: "Thất bại",
    },
    phases: {
      embed: "Nhúng prompt",
      denoise: "Khử nhiễu",
      decode: "Giải mã",
      save: "Lưu ảnh",
    },
  },
  library: {
    title: "Thư viện",
    empty: "Chưa có ảnh nào hoàn tất.",
    emptyHint:
      "Các công việc đã hoàn tất mà file PNG vẫn còn trên đĩa sẽ xuất hiện ở đây, mới nhất lên đầu.",
    downloadAll: "Tải tất cả (.zip)",
    downloadAllHint:
      "Nén toàn bộ ảnh đã tạo còn trên đĩa thành một file .zip để tải về.",
    refresh: "Làm mới thư viện",
    showMore: "Xem thêm (còn {{count}} ảnh)",
    openViewer: "Xem ảnh này",
    seedValue: "seed {{seed}}",
    items: "{{count}} ảnh",
    loadFailed: "Không tải được thư viện: {{message}}",
    imageMissing: "Không có ảnh — file có thể đã bị dọn khỏi đĩa.",
    copyPrompt: "Copy prompt",
    copiedPrompt: "Đã sao chép prompt.",
    copyFailed: "Không sao chép được prompt.",
    downloadImage: "Tải ảnh",
    close: "Đóng",
    prevImage: "Ảnh trước",
    nextImage: "Ảnh sau",
    position: "{{index}} / {{count}}",
  },
}

// NOTE(felix): Must match -Wl,--initial-memory in base.h.
const WASM_MEMORY_INITIAL_PAGES = 1024;
const WASM_MEMORY_MAXIMUM_PAGES_TO_TRY = [65536, 32768, 16384];
const WEBGL2_ATTRIBUTES = { alpha: false, antialias: false, depth: true, stencil: true };

const memory_is_shared = memory => typeof SharedArrayBuffer !== "undefined" && memory.buffer instanceof SharedArrayBuffer;

const memory_make = shared => {
    let memory = null;
    for (const maximum of WASM_MEMORY_MAXIMUM_PAGES_TO_TRY) {
        if (memory === null) {
            try {
                memory = new WebAssembly.Memory({ initial: WASM_MEMORY_INITIAL_PAGES, maximum, shared });
            } catch (error) {
                console.warn(`${shared ? "shared" : "unshared"} memory with ${maximum} pages refused:`, error);
            }
        }
    }
    return memory;
};

const MEMORY_SHARING_REFUSED_TEXT = "This build needs cross-origin isolation for shared memory between threads. Serve it over HTTPS or localhost with the headers Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp, or use a single-threaded build.";

const string_from_memory = (memory, pointer, count) => new TextDecoder().decode(new Uint8Array(memory.buffer).slice(pointer, pointer + count));

const imports_for_every_thread = (memory, main_time_origin, frame_request, console_write) => ({
    js_frame_request: frame_request,
    js_performance_now: () => performance.timeOrigin + performance.now() - main_time_origin,
    js_local_milliseconds_since_epoch: () => {
        const now = new Date();
        return now.getTime() - now.getTimezoneOffset() * 60000;
    },
    os_exit_js: code => {
        throw new Error(`os_exit(${code})`);
    },
    os_write_console_js: (pointer, count) => console_write(string_from_memory(memory, pointer, count)),
    thread_processor_count_js: () => memory_is_shared(memory) ? (navigator.hardwareConcurrency ?? 1) : 1,
});

const lane_thread_run = ({ module, memory, main_time_origin, thread, tls, stack_top }) => {
    const frame_request = () => postMessage({ kind: "frame_request" });
    const console_write = text => postMessage({ kind: "console", text });
    const available = imports_for_every_thread(memory, main_time_origin, frame_request, console_write);
    const env = { memory };
    for (const entry of WebAssembly.Module.imports(module)) {
        if (entry.kind === "function") env[entry.name] = available[entry.name] ?? (() => { throw new Error(`${entry.name} is only available on the render thread`); });
    }
    try {
        const instance = new WebAssembly.Instance(module, { env });
        instance.exports.__stack_pointer.value = stack_top;
        postMessage({ kind: "lane_ready" });
        instance.exports.thread_wasm_entry(thread, tls);
    } catch (error) {
        postMessage({ kind: "error", text: `${self.name}: ${error}\n${error.stack ?? ""}` });
    }
};

// NOTE(felix): The render side owns the WebGL context and the wasm instance that runs frames. It talks to the page side only through messages, so it runs the same in a worker (with an OffscreenCanvas, which iOS presents at 120 Hz) and on the main thread.
const render_side_start = async ({ canvas, main_time_origin, viewport, preferences, post }) => {
    const console_write = text => {
        console.log(text);
        post({ kind: "console", text });
    };
    let has_failed = false;
    const error_send = text => {
        has_failed = true;
        post({ kind: "error", text });
    };

    const memory_is_wanted_shared = globalThis.crossOriginIsolated === true;
    let memory = memory_make(memory_is_wanted_shared);
    if (memory === null) {
        post({ kind: "fatal", text: "This program needs WebAssembly memory, which this browser refused." });
        return null;
    }

    const gl = canvas.getContext("webgl2", WEBGL2_ATTRIBUTES);
    if (gl === null) {
        post({ kind: "fatal", text: "This program needs WebGL2, which is not available in this browser." });
        return null;
    }
    gl.getExtension("EXT_color_buffer_float");

    let wasm = null;
    const memory_u8 = () => new Uint8Array(memory.buffer);
    const memory_i32 = () => new Int32Array(memory.buffer);
    const memory_u32 = () => new Uint32Array(memory.buffer);
    const read_string = (pointer, count) => string_from_memory(memory, pointer, count);
    const read_cstring = pointer => {
        const bytes = memory_u8();
        let end = pointer;
        while (bytes[end] != 0) end += 1;
        return read_string(pointer, end - pointer);
    };

    const gl_objects = [null];
    const gl_uniform_locations = [null];
    const gl_object_add = object => {
        gl_objects.push(object);
        return gl_objects.length - 1;
    };
    const gl_generate = (count, pointer, create) => {
        const ids = memory_i32();
        for (let i = 0; i < count; i += 1) ids[(pointer >> 2) + i] = gl_object_add(create());
    };
    const gl_delete = (count, pointer, destroy) => {
        const ids = memory_i32();
        for (let i = 0; i < count; i += 1) {
            const id = ids[(pointer >> 2) + i];
            destroy(gl_objects[id]);
            gl_objects[id] = null;
        }
    };
    const gl_delete_one = (id, destroy) => {
        destroy(gl_objects[id]);
        gl_objects[id] = null;
    };
    const GL_FLOAT = 0x1406;
    const GL_HALF_FLOAT = 0x140B;
    const GL_UNSIGNED_SHORT = 0x1403;
    const GL_INFO_LOG_LENGTH = 0x8B84;
    const gl_pixel_view = type => {
        const buffer = memory.buffer;
        let view = new Uint8Array(buffer);
        if (type == GL_HALF_FLOAT || type == GL_UNSIGNED_SHORT) view = new Uint16Array(buffer);
        if (type == GL_FLOAT) view = new Float32Array(buffer);
        return view;
    };
    const gl_pixel_offset = (type, pointer) => pointer / gl_pixel_view(type).BYTES_PER_ELEMENT;
    const gl_integer_from_parameter = value => {
        let integer = value;
        if (value === true) integer = 1;
        if (value === false) integer = 0;
        return integer;
    };
    const gl_write_info_log = (log, capacity, length_pointer, log_pointer) => {
        const bytes = new TextEncoder().encode(log ?? "");
        const count = Math.max(0, Math.min(bytes.length, capacity - 1));
        const memory = memory_u8();
        memory.set(bytes.subarray(0, count), log_pointer);
        memory[log_pointer + count] = 0;
        if (length_pointer != 0) memory_i32()[length_pointer >> 2] = count;
    };

    const gl_imports = {
        glActiveTexture: texture => gl.activeTexture(texture),
        glAttachShader: (program, shader) => gl.attachShader(gl_objects[program], gl_objects[shader]),
        glBindBuffer: (target, buffer) => gl.bindBuffer(target, gl_objects[buffer]),
        glBindBufferRange: (target, index, buffer, offset, size) => gl.bindBufferRange(target, index, gl_objects[buffer], offset, size),
        glBindFramebuffer: (target, framebuffer) => gl.bindFramebuffer(target, gl_objects[framebuffer]),
        glBindRenderbuffer: (target, renderbuffer) => gl.bindRenderbuffer(target, gl_objects[renderbuffer]),
        glBindTexture: (target, texture) => gl.bindTexture(target, gl_objects[texture]),
        glBlitFramebuffer: (source_x0, source_y0, source_x1, source_y1, destination_x0, destination_y0, destination_x1, destination_y1, mask, filter) => gl.blitFramebuffer(source_x0, source_y0, source_x1, source_y1, destination_x0, destination_y0, destination_x1, destination_y1, mask, filter),
        glBindVertexArray: array => gl.bindVertexArray(gl_objects[array]),
        glBlendFunc: (source, destination) => gl.blendFunc(source, destination),
        glBufferData: (target, size, data, usage) => {
            if (data == 0) gl.bufferData(target, size, usage);
            else gl.bufferData(target, memory_u8(), usage, data, size);
        },
        glCheckFramebufferStatus: target => gl.checkFramebufferStatus(target),
        glClear: mask => gl.clear(mask),
        glClearColor: (red, green, blue, alpha) => gl.clearColor(red, green, blue, alpha),
        glCompileShader: shader => gl.compileShader(gl_objects[shader]),
        glCreateProgram: () => gl_object_add(gl.createProgram()),
        glCreateShader: type => gl_object_add(gl.createShader(type)),
        glCullFace: mode => gl.cullFace(mode),
        glDebugMessageCallbackKHR: () => {},
        glDeleteBuffers: (count, pointer) => gl_delete(count, pointer, object => gl.deleteBuffer(object)),
        glDeleteFramebuffers: (count, pointer) => gl_delete(count, pointer, object => gl.deleteFramebuffer(object)),
        glDeleteProgram: program => gl_delete_one(program, object => gl.deleteProgram(object)),
        glDeleteRenderbuffers: (count, pointer) => gl_delete(count, pointer, object => gl.deleteRenderbuffer(object)),
        glDeleteShader: shader => gl_delete_one(shader, object => gl.deleteShader(object)),
        glDeleteTextures: (count, pointer) => gl_delete(count, pointer, object => gl.deleteTexture(object)),
        glDepthFunc: function_ => gl.depthFunc(function_),
        glDepthMask: flag => gl.depthMask(flag != 0),
        glDisable: capability => gl.disable(capability),
        glDisableVertexAttribArray: index => gl.disableVertexAttribArray(index),
        glDrawArraysInstanced: (mode, first, count, instance_count) => gl.drawArraysInstanced(mode, first, count, instance_count),
        glDrawElementsInstanced: (mode, count, type, offset, instance_count) => gl.drawElementsInstanced(mode, count, type, offset, instance_count),
        glEnable: capability => gl.enable(capability),
        glEnableVertexAttribArray: index => gl.enableVertexAttribArray(index),
        glFramebufferRenderbuffer: (target, attachment, renderbuffer_target, renderbuffer) => gl.framebufferRenderbuffer(target, attachment, renderbuffer_target, gl_objects[renderbuffer]),
        glFramebufferTexture2D: (target, attachment, texture_target, texture, level) => gl.framebufferTexture2D(target, attachment, texture_target, gl_objects[texture], level),
        glGenBuffers: (count, pointer) => gl_generate(count, pointer, () => gl.createBuffer()),
        glGenFramebuffers: (count, pointer) => gl_generate(count, pointer, () => gl.createFramebuffer()),
        glGenRenderbuffers: (count, pointer) => gl_generate(count, pointer, () => gl.createRenderbuffer()),
        glGenTextures: (count, pointer) => gl_generate(count, pointer, () => gl.createTexture()),
        glGenVertexArrays: (count, pointer) => gl_generate(count, pointer, () => gl.createVertexArray()),
        glGenerateMipmap: target => gl.generateMipmap(target),
        glGetActiveUniformBlockiv: (program, index, name, pointer) => {
            memory_i32()[pointer >> 2] = gl_integer_from_parameter(gl.getActiveUniformBlockParameter(gl_objects[program], index, name));
        },
        glGetIntegerv: (name, pointer) => {
            memory_i32()[pointer >> 2] = gl_integer_from_parameter(gl.getParameter(name));
        },
        glGetProgramInfoLog: (program, capacity, length_pointer, log_pointer) => gl_write_info_log(gl.getProgramInfoLog(gl_objects[program]), capacity, length_pointer, log_pointer),
        glGetProgramiv: (program, name, pointer) => {
            let value = 0;
            if (name == GL_INFO_LOG_LENGTH) value = (gl.getProgramInfoLog(gl_objects[program]) ?? "").length + 1;
            else value = gl.getProgramParameter(gl_objects[program], name);
            memory_i32()[pointer >> 2] = gl_integer_from_parameter(value);
        },
        glGetShaderInfoLog: (shader, capacity, length_pointer, log_pointer) => gl_write_info_log(gl.getShaderInfoLog(gl_objects[shader]), capacity, length_pointer, log_pointer),
        glGetShaderiv: (shader, name, pointer) => {
            let value = 0;
            if (name == GL_INFO_LOG_LENGTH) value = (gl.getShaderInfoLog(gl_objects[shader]) ?? "").length + 1;
            else value = gl.getShaderParameter(gl_objects[shader], name);
            memory_i32()[pointer >> 2] = gl_integer_from_parameter(value);
        },
        glGetUniformBlockIndex: (program, name) => gl.getUniformBlockIndex(gl_objects[program], read_cstring(name)),
        glGetUniformLocation: (program, name) => {
            const location = gl.getUniformLocation(gl_objects[program], read_cstring(name));
            let id = -1;
            if (location !== null) {
                gl_uniform_locations.push(location);
                id = gl_uniform_locations.length - 1;
            }
            return id;
        },
        glLinkProgram: program => gl.linkProgram(gl_objects[program]),
        glPixelStorei: (name, value) => gl.pixelStorei(name, value),
        glReadPixels: (x, y, width, height, format, type, pointer) => gl.readPixels(x, y, width, height, format, type, gl_pixel_view(type), gl_pixel_offset(type, pointer)),
        glRenderbufferStorage: (target, format, width, height) => gl.renderbufferStorage(target, format, width, height),
        glScissor: (x, y, width, height) => gl.scissor(x, y, width, height),
        glShaderSource: (shader, count, strings_pointer, lengths_pointer) => {
            const pointers = memory_u32();
            const lengths = memory_i32();
            let source = "";
            for (let i = 0; i < count; i += 1) {
                const pointer = pointers[(strings_pointer >> 2) + i];
                const length = lengths_pointer == 0 ? -1 : lengths[(lengths_pointer >> 2) + i];
                source += length < 0 ? read_cstring(pointer) : read_string(pointer, length);
            }
            gl.shaderSource(gl_objects[shader], source);
        },
        glTexImage2D: (target, level, internal_format, width, height, border, format, type, pixels) => {
            if (pixels == 0) gl.texImage2D(target, level, internal_format, width, height, border, format, type, null);
            else gl.texImage2D(target, level, internal_format, width, height, border, format, type, gl_pixel_view(type), gl_pixel_offset(type, pixels));
        },
        glTexParameteri: (target, name, value) => gl.texParameteri(target, name, value),
        glTexSubImage2D: (target, level, x, y, width, height, format, type, pixels) => gl.texSubImage2D(target, level, x, y, width, height, format, type, gl_pixel_view(type), gl_pixel_offset(type, pixels)),
        glUniform1i: (location, value) => gl.uniform1i(gl_uniform_locations[location] ?? null, value),
        glUniform2f: (location, x, y) => gl.uniform2f(gl_uniform_locations[location] ?? null, x, y),
        glUniformBlockBinding: (program, index, binding) => gl.uniformBlockBinding(gl_objects[program], index, binding),
        glUseProgram: program => gl.useProgram(gl_objects[program]),
        glVertexAttribDivisor: (index, divisor) => gl.vertexAttribDivisor(index, divisor),
        glVertexAttribIPointer: (index, size, type, stride, offset) => gl.vertexAttribIPointer(index, size, type, stride, offset),
        glVertexAttribPointer: (index, size, type, normalised, stride, offset) => gl.vertexAttribPointer(index, size, type, normalised != 0, stride, offset),
        glViewport: (x, y, width, height) => gl.viewport(x, y, width, height),
    };

    // NOTE(felix): Safari holds requestAnimationFrame to 60 Hz, also in workers, but presents an OffscreenCanvas frame as soon as a task ends. So a worker paces frames with timers.
    const renders_in_worker = typeof WorkerGlobalScope !== "undefined";
    const WORKER_FRAME_INTERVAL_MILLISECONDS = 1000 / 120;
    let frame_is_scheduled = false;
    let frame_timer = 0;
    let frame_start_time = -Infinity;
    let frame_wanted_time = 0;
    const frame_request = () => {
        if (!frame_is_scheduled && !has_failed) {
            frame_is_scheduled = true;
            const now = performance.now();
            frame_wanted_time = Math.max(now, frame_start_time + WORKER_FRAME_INTERVAL_MILLISECONDS);
            if (renders_in_worker) setTimeout(frame, frame_wanted_time - now);
            else requestAnimationFrame(frame);
        }
    };
    const page_call = (name, ...args) => post({ kind: "call", name, args });

    const FRAME_GAP_FOR_ANIMATION_MILLISECONDS = 50;
    const IDLE_MILLISECONDS_TO_END_ANIMATION = 300;
    const FRAME_RATE_WINDOW_MILLISECONDS = 500;
    let consecutive_frame_count = 0;
    let animation_is_reported = false;
    let animation_end_timer = 0;
    let frame_rate_window_start_time = 0;
    let frame_rate_window_frame_count = 0;
    const frame_statistics = { camera_path: "none", work_milliseconds_sum: 0, work_milliseconds_largest: 0, lateness_milliseconds_sum: 0, camera_milliseconds_sum: 0, camera_frame_count: 0 };
    const frame_timing_note = now => {
        const is_consecutive = now - frame_start_time < FRAME_GAP_FOR_ANIMATION_MILLISECONDS;
        consecutive_frame_count = is_consecutive ? consecutive_frame_count + 1 : 0;
        if (consecutive_frame_count >= 3 && !animation_is_reported) {
            animation_is_reported = true;
            page_call("display_high_rate_set", true);
        }
        clearTimeout(animation_end_timer);
        animation_end_timer = setTimeout(() => {
            if (animation_is_reported) page_call("display_high_rate_set", false);
            animation_is_reported = false;
        }, IDLE_MILLISECONDS_TO_END_ANIMATION);

        frame_rate_window_frame_count += 1;
        const window_milliseconds = now - frame_rate_window_start_time;
        if (window_milliseconds >= FRAME_RATE_WINDOW_MILLISECONDS) {
            const frame_count = Math.max(frame_rate_window_frame_count, 1);
            page_call("frame_rate_show", {
                frames_per_second: Math.round(frame_rate_window_frame_count * 1000 / window_milliseconds),
                renders_in_worker,
                work_milliseconds_average: frame_statistics.work_milliseconds_sum / frame_count,
                work_milliseconds_largest: frame_statistics.work_milliseconds_largest,
                lateness_milliseconds_average: frame_statistics.lateness_milliseconds_sum / frame_count,
                camera_milliseconds_average: frame_statistics.camera_milliseconds_sum / Math.max(frame_statistics.camera_frame_count, 1),
                camera_frames_per_second: Math.round(frame_statistics.camera_frame_count * 1000 / window_milliseconds),
                camera_path: frame_statistics.camera_path,
            });
            frame_statistics.work_milliseconds_sum = 0;
            frame_statistics.work_milliseconds_largest = 0;
            frame_statistics.lateness_milliseconds_sum = 0;
            frame_statistics.camera_milliseconds_sum = 0;
            frame_statistics.camera_frame_count = 0;
            frame_rate_window_start_time = now;
            frame_rate_window_frame_count = 0;
        }
        frame_start_time = now;
    };
    // NOTE(felix): A browser starts a worker only while the main thread is idle, and the main thread can not block in wasm, so it would spin forever waiting on lanes that never start. Frames wait until every lane runs.
    let lane_started_count = 0;
    let lane_ready_count = 0;

    const imports_make = () => ({ env: {
        memory,
        ...gl_imports,
        ...imports_for_every_thread(memory, main_time_origin, frame_request, console_write),
        thread_start_js: (thread, tls, stack_top) => {
            lane_started_count += 1;
            post({ kind: "lane_start", lane: { kind: "lane", module: wasm.module, memory, main_time_origin, thread, tls, stack_top } });
            return 1;
        },
        js_page_background_set: color => page_call("page_background_set", color),
        js_camera_start: () => page_call("camera_start"),
        js_camera_still_take: () => page_call("camera_still_take"),
        js_camera_stop: () => page_call("camera_stop"),
        js_file_write: (name_cstring, pointer, count) => {
            const bytes = memory_u8().slice(pointer, pointer + count);
            post({ kind: "call", name: "file_write", args: [read_cstring(name_cstring), bytes] }, [bytes.buffer]);
        },
        js_file_save_offer: (name_cstring, pointer, count) => {
            const bytes = memory_u8().slice(pointer, pointer + count);
            post({ kind: "call", name: "file_save_offer", args: [read_cstring(name_cstring), bytes] }, [bytes.buffer]);
        },
        js_clipboard_image_set: (pointer, width, height) => {
            const pixels = memory_u8().slice(pointer, pointer + width * height * 4);
            post({ kind: "call", name: "clipboard_image_set", args: [pixels, width, height] }, [pixels.buffer]);
        },
        js_gesture_rectangle_set: (action, left, top, right, bottom) => page_call("gesture_rectangle_set", action, left, top, right, bottom),
        js_set_cursor_shape: shape => page_call("cursor_shape_set", shape),
        js_clipboard_text_set: (pointer, count) => page_call("clipboard_text_set", read_string(pointer, count)),
        js_text_input_set: (is_active, field_changed, left, top, right, bottom, flags) => page_call("text_input_set", is_active, field_changed, left, top, right, bottom, flags),
        js_window_title_set: (pointer, count) => page_call("window_title_set", read_string(pointer, count)),
        js_window_dark_set: is_dark => page_call("window_dark_set", is_dark),
    } });

    const module_url = new URL(import.meta.url);
    module_url.pathname = module_url.pathname.replace(/\.js$/, ".wasm");
    const module = await WebAssembly.compileStreaming(fetch(module_url));
    let instance = null;
    try {
        instance = await WebAssembly.instantiate(module, imports_make());
    } catch (error) {
        const memory_sharing_differs = error instanceof WebAssembly.LinkError;
        if (!memory_sharing_differs) throw error;
        const other_memory = memory_make(!memory_is_shared(memory));
        if (other_memory === null) {
            post({ kind: "fatal", text: MEMORY_SHARING_REFUSED_TEXT });
            return null;
        }
        memory = other_memory;
        instance = await WebAssembly.instantiate(module, imports_make());
    }
    wasm = { module, instance };
    const exports = wasm.instance.exports;

    const write_js_string = string => {
        const temp_js_string_capacity = 1 << 16;
        const bytes = new TextEncoder().encode(string).subarray(0, temp_js_string_capacity);
        const buffer = exports.platform__get_temp_js_string_buffer();
        memory_u8().set(bytes, buffer);
        return [buffer, bytes.length];
    };

    const update_and_render = () => {
        if (lane_ready_count < lane_started_count) return;
        if (canvas.width != viewport.width || canvas.height != viewport.height) {
            canvas.width = viewport.width;
            canvas.height = viewport.height;
        }
        const inset = viewport.safe_area_insets;
        const milliseconds_until_requested_frame = exports.platform__update_and_render(viewport.width, viewport.height, viewport.dpi_scale, inset[0], inset[1], inset[2], inset[3], viewport.hover_is_supported ? 1 : 0);
        clearTimeout(frame_timer);
        if (milliseconds_until_requested_frame >= 0) frame_timer = setTimeout(frame_request, milliseconds_until_requested_frame);
    };
    function frame() {
        frame_is_scheduled = false;
        const start = performance.now();
        frame_statistics.lateness_milliseconds_sum += Math.max(0, start - frame_wanted_time);
        frame_timing_note(start);
        try {
            update_and_render();
            const work_milliseconds = performance.now() - start;
            frame_statistics.work_milliseconds_sum += work_milliseconds;
            frame_statistics.work_milliseconds_largest = Math.max(frame_statistics.work_milliseconds_largest, work_milliseconds);
        } catch (error) {
            error_send(`${error}\n${error.stack ?? ""}`);
        }
    }

    const receive = message => {
        try {
            switch (message.kind) {
                case "frame_request": frame_request(); break;
                case "lane_ready": {
                    lane_ready_count += 1;
                    frame_request();
                } break;
                case "viewport": {
                    viewport = message.viewport;
                    frame_request();
                } break;
                case "preferences": {
                    exports.platform__preferences_set(message.flags);
                    frame_request();
                } break;
                case "window_focus": {
                    exports.platform__window_focus_set(message.is_focused);
                    frame_request();
                } break;
                case "keys_release": {
                    exports.platform__keys_release();
                    frame_request();
                } break;
                case "mouse_move": {
                    viewport.hover_is_supported = message.hover_is_supported;
                    if (exports.platform__on_mouse_move(message.x, message.y)) frame_request();
                } break;
                case "mouse_down": {
                    viewport.hover_is_supported = message.hover_is_supported;
                    exports.platform__on_mouse_move(message.x, message.y);
                    exports.platform__on_mouse_down(message.button);
                    update_and_render();
                } break;
                case "mouse_up": {
                    exports.platform__on_mouse_up(message.button);
                    frame_request();
                } break;
                case "scroll": {
                    exports.platform__on_scroll(message.x, message.y);
                    frame_request();
                } break;
                case "key_down": {
                    if (message.code !== null) {
                        const [buffer, length] = write_js_string(message.code);
                        exports.platform__on_key_down(buffer, length);
                    }
                    if (message.text !== null) {
                        const [text_buffer, text_length] = write_js_string(message.text);
                        exports.platform__on_text(text_buffer, text_length);
                    }
                    frame_request();
                } break;
                case "key_up": {
                    const [buffer, length] = write_js_string(message.code);
                    exports.platform__on_key_up(buffer, length);
                    frame_request();
                } break;
                case "composition": {
                    const [buffer, length] = write_js_string(message.text);
                    exports.platform__on_composition(buffer, length, message.caret);
                    frame_request();
                } break;
                case "text_commit": {
                    exports.platform__on_composition(0, 0, 0);
                    if (message.text.length > 0) {
                        const [buffer, length] = write_js_string(message.text);
                        exports.platform__on_text(buffer, length);
                    }
                    frame_request();
                } break;
                case "paste": {
                    const clipboard_capacity = 1 << 20;
                    const clipboard_pointer = exports.platform__clipboard_buffer();
                    const clipboard = memory_u8().subarray(clipboard_pointer, clipboard_pointer + clipboard_capacity);
                    const { written } = new TextEncoder().encodeInto(message.text, clipboard);
                    exports.platform__on_paste(written);
                    frame_request();
                } break;
                case "clipboard_image_result": {
                    exports.platform__on_clipboard_image_result(message.result);
                    frame_request();
                } break;
                case "file_save_result": {
                    exports.platform__on_file_save_result(message.result);
                    frame_request();
                } break;
                case "camera_status": {
                    exports.platform__camera_status_set(message.status);
                    frame_request();
                } break;
                case "camera_frame": {
                    const camera_start_time = performance.now();
                    const { width, height, is_still, is_front_facing } = message;
                    const pixels = new Uint8Array(message.pixels);
                    const pointer = exports.platform__camera_buffer(width, height, false);
                    memory_u8().set(pixels, pointer);
                    exports.platform__camera_written(width, height, false, is_front_facing);
                    if (is_still) {
                        const still_pointer = exports.platform__camera_buffer(width, height, true);
                        memory_u8().set(pixels, still_pointer);
                        exports.platform__camera_written(width, height, true, is_front_facing);
                    }
                    frame_statistics.camera_milliseconds_sum += performance.now() - camera_start_time;
                    frame_statistics.camera_frame_count += 1;
                    frame_statistics.camera_path = message.path;
                    post({ kind: "camera_frame_used", pixels: message.pixels }, [message.pixels]);
                    frame_request();
                } break;
                default: break;
            }
        } catch (error) {
            error_send(`${error}\n${error.stack ?? ""}`);
        }
    };


    exports.platform__preferences_set(preferences);
    exports.platform__start();
    frame_request();
    return receive;
};

const is_worker = typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope;
if (is_worker) {
    const waiting_messages = [];
    let receive = null;
    globalThis.onmessage = ({ data }) => {
        if (data.kind === "lane") lane_thread_run(data);
        else if (data.kind === "render") {
            const post = (message, transfer) => postMessage(message, transfer ?? []);
            render_side_start({ ...data, post }).then(started => {
                receive = started;
                if (receive !== null) for (const message of waiting_messages) receive(message);
                waiting_messages.length = 0;
            }).catch(error => post({ kind: "error", text: `render thread: ${error}\n${error.stack ?? ""}` }));
        } else if (receive !== null) receive(data);
        else waiting_messages.push(data);
    };
}

export async function start(container) {
    const console_lines = [];
    const console_remember = text => {
        console_lines.push(text);
        if (console_lines.length > 40) console_lines.shift();
    };
    let has_failed = false;
    const error_show = text => {
        has_failed = true;
        let panel = document.getElementById("base_error_panel");
        if (panel === null) {
            panel = document.createElement("pre");
            panel.id = "base_error_panel";
            panel.style.cssText = "position: fixed; left: 0; right: 0; top: 0; max-height: 60%; overflow: auto; margin: 0; padding: calc(env(safe-area-inset-top) + 8px) 8px 8px 8px; background: rgb(110 0 0 / 0.92); color: white; font: 11px/1.35 ui-monospace, monospace; white-space: pre-wrap; z-index: 2147483647;";
            document.body.append(panel);
            panel.textContent = console_lines.length > 0 ? `Last console output:\n${console_lines.join("\n")}\n\n` : "";
        }
        panel.textContent += `${text}\n`;
        console.error(text);
    };
    window.addEventListener("error", e => error_show(`${e.message} (${e.filename}:${e.lineno})`));
    window.addEventListener("unhandledrejection", e => error_show(`unhandled rejection: ${e.reason?.stack ?? e.reason}`));

    const canvas = document.createElement("canvas");
    canvas.style.display = "block";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.outline = "none";
    canvas.style.touchAction = "none";
    canvas.style.webkitUserSelect = "none";
    canvas.style.webkitTouchCallout = "none";
    canvas.tabIndex = 0;
    container.append(canvas);

    const safe_area_probe = document.createElement("div");
    safe_area_probe.style.cssText = "position: fixed; left: 0; top: 0; width: 0; height: 0; visibility: hidden; pointer-events: none; padding: env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left);";
    const text_input = document.createElement("textarea");
    text_input.autocomplete = "off";
    text_input.spellcheck = false;
    text_input.setAttribute("autocorrect", "off");
    text_input.setAttribute("autocapitalize", "off");
    text_input.tabIndex = -1;
    text_input.style.cssText = "position: fixed; left: 0; top: 0; width: 1px; height: 1px; margin: 0; padding: 0; border: 0; outline: none; resize: none; overflow: hidden; white-space: pre; opacity: 0; pointer-events: none;";
    container.append(text_input);
    container.append(safe_area_probe);
    let text_input_is_active = false;

    // NOTE(felix): Must match App_Preference_* in base.h.
    const preference_queries = [
        { query: matchMedia("(prefers-color-scheme: dark)"), flag: 1 << 0 },
        { query: matchMedia("(prefers-contrast: more)"), flag: 1 << 1 },
        { query: matchMedia("(forced-colors: active)"), flag: 1 << 1 },
        { query: matchMedia("(prefers-reduced-motion: reduce)"), flag: 1 << 2 },
        { query: matchMedia("(prefers-reduced-transparency: reduce)"), flag: 1 << 3 },
    ];
    const preferences_read = () => preference_queries.reduce((flags, entry) => entry.query.matches ? flags | entry.flag : flags, 0);

    let hover_is_supported = matchMedia("(hover: hover)").matches;
    const viewport_read = () => {
        const safe_area = getComputedStyle(safe_area_probe);
        const safe_area_inset = side => (parseFloat(safe_area[`padding${side}`]) || 0) * devicePixelRatio;
        return {
            width: Math.max(Math.round(canvas.clientWidth * devicePixelRatio), 1),
            height: Math.max(Math.round(canvas.clientHeight * devicePixelRatio), 1),
            dpi_scale: devicePixelRatio,
            safe_area_insets: [safe_area_inset("Left"), safe_area_inset("Top"), safe_area_inset("Right"), safe_area_inset("Bottom")],
            hover_is_supported,
        };
    };

    const camera_status = { off: 0, starting: 1, running: 2, permission_denied: 3, not_available: 4 };
    const camera = {
        generation: 0,
        stream: null,
        track: null,
        video: null,
        canvas: null,
        context: null,
        is_running: false,
        is_front_facing: false,
        frame_is_new: false,
        frame_is_in_flight: false,
        still_is_from_video: false,
    };
    const camera_readback = { gl: null, texture: null, framebuffer: null, pack_buffer: null, pack_buffer_byte_count: 0, checked_size: "", check_result: "not checked", is_usable: true, result: "not run", upload_milliseconds: 0, wait_milliseconds: 0 };
    const camera_buffer_pool = [];

    let render_send = null;
    const high_rate_scroller = document.createElement("div");
    high_rate_scroller.style.cssText = "position: fixed; left: 0; top: 0; width: 2px; height: 2px; overflow: scroll; opacity: 0; pointer-events: none; scrollbar-width: none;";
    const high_rate_scroller_content = document.createElement("div");
    high_rate_scroller_content.style.cssText = "width: 2px; height: 8px;";
    high_rate_scroller.append(high_rate_scroller_content);
    container.append(high_rate_scroller);
    let high_rate_scroll_timer = 0;
    let high_rate_scroll_is_down = false;

    const frame_rate_label = location.search.includes("fps") ? document.createElement("div") : null;
    if (frame_rate_label !== null) {
        frame_rate_label.style.cssText = "position: fixed; right: 4px; top: env(safe-area-inset-top); padding: 2px 6px; background: rgb(0 0 0 / 0.6); color: white; font: 12px ui-monospace, monospace; pointer-events: none; z-index: 10; white-space: pre-wrap; max-width: calc(100vw - 8px);";
        container.append(frame_rate_label);
    }

    const page_calls = {
        display_high_rate_set: is_wanted => {
            clearInterval(high_rate_scroll_timer);
            high_rate_scroll_timer = 0;
            if (is_wanted) {
                const HIGH_RATE_SCROLL_INTERVAL_MILLISECONDS = 150;
                high_rate_scroll_timer = setInterval(() => {
                    high_rate_scroll_is_down = !high_rate_scroll_is_down;
                    high_rate_scroller.scrollTo({ top: high_rate_scroll_is_down ? 6 : 0, behavior: "smooth" });
                }, HIGH_RATE_SCROLL_INTERVAL_MILLISECONDS);
            }
            if (frame_rate_label !== null) frame_rate_label.dataset.highRate = is_wanted ? "1" : "0";
        },
        frame_rate_show: statistics => {
            if (frame_rate_label !== null) {
                const lines = [
                    `${statistics.frames_per_second} fps · ${statistics.renders_in_worker ? "worker" : "main thread"} · ${frame_rate_label.dataset.highRate === "1" ? "animating" : "idle"}`,
                    `work ${statistics.work_milliseconds_average.toFixed(1)} ms average, ${statistics.work_milliseconds_largest.toFixed(1)} ms largest`,
                    `timer late ${statistics.lateness_milliseconds_average.toFixed(1)} ms average`,
                    `camera ${statistics.camera_frames_per_second} frames/s, ${statistics.camera_milliseconds_average.toFixed(1)} ms each, ${statistics.camera_path}`,
                    `camera readback: ${camera_readback.result}`,
                ];
                frame_rate_label.textContent = lines.join(String.fromCharCode(10));
            }
        },
        page_background_set: color => {
            const css_color = `rgb(${color >>> 24} ${(color >>> 16) & 0xff} ${(color >>> 8) & 0xff})`;
            document.documentElement.style.backgroundColor = css_color;
            document.body.style.backgroundColor = css_color;
            let theme_color = document.querySelector("meta[name=theme-color]");
            if (theme_color === null) {
                theme_color = document.createElement("meta");
                theme_color.name = "theme-color";
                document.head.append(theme_color);
            }
            theme_color.content = css_color;
        },
        camera_start: () => camera_start(),
        camera_still_take: () => camera_still_take(),
        camera_stop: () => camera_stop(),
        file_write: (name, bytes) => {
            console.assert(!name.includes("/") && !name.includes("\\"), "js_file_write: path separators forbidden in name", name);
            const blob = new Blob([bytes]);
            const a = document.createElement("a");
            a.href = URL.createObjectURL(blob);
            a.download = name;
            a.click();
            URL.revokeObjectURL(a.href);
        },
        // NOTE(felix): Must match Cursor_Shape in base.h.
        cursor_shape_set: shape => {
            canvas.style.cursor = ["", "none", "col-resize", "row-resize", "nwse-resize", "nesw-resize", "text"][shape];
        },
        file_save_offer: (name, bytes) => {
            const extension = name.slice(name.lastIndexOf(".") + 1).toLowerCase();
            const types = { png: "image/png", jpg: "image/jpeg", bmp: "image/bmp", tga: "image/x-tga" };
            offered_file = new File([bytes], name, { type: types[extension] ?? "application/octet-stream" });
        },
        clipboard_image_set: async (pixels, width, height) => {
            const image_canvas = new OffscreenCanvas(width, height);
            image_canvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer), width, height), 0, 0);
            const blob = await image_canvas.convertToBlob({ type: "image/png" });
            if (clipboard_image_resolve !== null) {
                clipboard_image_resolve(blob);
                clipboard_image_resolve = null;
            } else {
                navigator.clipboard.write([new ClipboardItem({ "image/png": blob })])
                    .then(() => clipboard_image_result_send(platform_result.done))
                    .catch(error => clipboard_image_result_send(platform_result.failed, error));
            }
        },
        gesture_rectangle_set: (action, left, top, right, bottom) => {
            gesture_rectangles[action] = right > left && bottom > top ? { left, top, right, bottom } : null;
        },
        clipboard_text_set: text => {
            navigator.clipboard.writeText(text).catch(error => console.warn("clipboard write refused:", error));
        },
        // NOTE(felix): Must match App_Text_Input_Flag_* in base.h.
        text_input_set: (is_active, field_changed, left, top, right, bottom, flags) => {
            const is_multi_line = (flags & (1 << 0)) !== 0;
            const is_search = (flags & (1 << 1)) !== 0;
            const canvas_rectangle = canvas.getBoundingClientRect();
            const height = Math.max((bottom - top) / devicePixelRatio, 1);
            const style = text_input.style;
            style.left = `${canvas_rectangle.left + left / devicePixelRatio}px`;
            style.top = `${canvas_rectangle.top + top / devicePixelRatio}px`;
            style.height = `${height}px`;
            style.fontSize = `${height}px`;
            style.lineHeight = `${height}px`;
            text_input.enterKeyHint = is_multi_line ? "enter" : is_search ? "search" : "done";
            text_input.inputMode = is_search ? "search" : "text";
            const ends = text_input_is_active && (!is_active || field_changed);
            if (ends) {
                text_input_is_active = false;
                const had_focus = document.activeElement === text_input;
                text_input.blur();
                text_input.value = "";
                if (had_focus && !is_active) canvas.focus({ preventScroll: true });
            }
            if (is_active && !text_input_is_active) {
                text_input_is_active = true;
                text_input.value = "";
                text_input.focus({ preventScroll: true });
            }
        },
        window_title_set: text => {
            document.title = text;
        },
        window_dark_set: is_dark => {
            document.documentElement.style.colorScheme = is_dark ? "dark" : "light";
        },
    };
    const lane_workers = [];
    const page_receive = message => {
        switch (message.kind) {
            case "lane_start": {
                const worker = new Worker(import.meta.url, { type: "module", name: `lane thread ${lane_workers.length + 1}` });
                worker.onmessage = ({ data }) => {
                    if (data.kind === "frame_request" || data.kind === "lane_ready") render_send({ kind: data.kind });
                    if (data.kind === "console") {
                        console.log(data.text);
                        console_remember(data.text);
                    }
                    if (data.kind === "error") error_show(data.text);
                };
                worker.onerror = e => error_show(`${worker.name ?? "lane thread"}: ${e.message} (${e.filename}:${e.lineno})`);
                worker.postMessage(message.lane);
                lane_workers.push(worker);
            } break;
            case "call": page_calls[message.name](...message.args); break;
            case "console": console_remember(message.text); break;
            case "error": error_show(message.text); break;
            case "fatal": container.textContent = message.text; break;
            case "camera_frame_used": {
                const CAMERA_BUFFER_POOL_CAPACITY = 3;
                if (message.pixels instanceof ArrayBuffer && camera_buffer_pool.length < CAMERA_BUFFER_POOL_CAPACITY) camera_buffer_pool.push(message.pixels);
                camera.frame_is_in_flight = false;
                camera_send();
            } break;
            default: break;
        }
    };

    const camera_image_data_read = (source, width, height) => {
        if (camera.canvas === null) {
            camera.canvas = document.createElement("canvas");
            camera.context = camera.canvas.getContext("2d", { willReadFrequently: true });
        }
        if (camera.canvas.width !== width || camera.canvas.height !== height) {
            camera.canvas.width = width;
            camera.canvas.height = height;
        }
        camera.context.drawImage(source, 0, 0, width, height);
        return camera.context.getImageData(0, 0, width, height).data.buffer;
    };
    const camera_readback_check = (source, width, height, buffer) => {
        const reference = new Uint8Array(camera_image_data_read(source, width, height));
        const readback = new Uint8Array(buffer);
        const SAMPLE_COUNT = 4096;
        const pixel_count = width * height;
        let aligned_difference_sum = 0;
        let rotated_difference_sum = 0;
        const channel_bias_sums = [0, 0, 0];
        for (let sample = 0; sample < SAMPLE_COUNT; sample += 1) {
            const pixel = Math.floor(sample * pixel_count / SAMPLE_COUNT);
            const offset = pixel * 4;
            const rotated_offset = (pixel_count - 1 - pixel) * 4;
            for (let channel = 0; channel < 3; channel += 1) {
                const signed_difference = readback[offset + channel] - reference[offset + channel];
                aligned_difference_sum += Math.abs(signed_difference);
                channel_bias_sums[channel] += signed_difference;
                rotated_difference_sum += Math.abs(readback[offset + channel] - reference[rotated_offset + channel]);
            }
        }
        const aligned_difference = aligned_difference_sum / (SAMPLE_COUNT * 3);
        const rotated_difference = rotated_difference_sum / (SAMPLE_COUNT * 3);
        const channel_biases = channel_bias_sums.map(sum => (sum / SAMPLE_COUNT).toFixed(1)).join(" ");
        const EXACT_DIFFERENCE_MAX = 6;
        const COLOUR_DIFFERENCE_MAX = 20;
        const is_exact = aligned_difference <= EXACT_DIFFERENCE_MAX;
        const is_aligned_with_colour_difference = aligned_difference <= COLOUR_DIFFERENCE_MAX && aligned_difference < 0.5 * rotated_difference;
        const matches = is_exact || is_aligned_with_colour_difference;
        camera_readback.check_result = `${matches ? "matches" : "differs from"} image data at ${width}x${height}: difference ${aligned_difference.toFixed(1)}, rotated ${rotated_difference.toFixed(1)}, bias rgb ${channel_biases}`;
        return matches;
    };
    const camera_frame_send = (pixels, path, width, height, is_still) => {
        camera.frame_is_in_flight = true;
        render_send({ kind: "camera_frame", pixels, path, width, height, is_still, is_front_facing: camera.is_front_facing }, [pixels]);
    };
    const camera_image_data_send = (source, width, height, is_still) => camera_frame_send(camera_image_data_read(source, width, height), "image data", width, height, is_still);
    // NOTE(felix): Safari ignores copyTo's format option and gives VideoFrames without the rotation the video element applies, so camera pixels come from a WebGL upload of the video. getImageData allocates about 8 MB per frame, and a synchronous readPixels stalls the main thread, so the readback goes through a pixel pack buffer and a fence into pooled buffers.
    const camera_write = (source, width, height, is_still) => {
        const byte_count = width * height * 4;
        let readback_is_started = false;
        if (camera_readback.is_usable) {
            try {
                if (camera_readback.gl === null) {
                    const gl = new OffscreenCanvas(1, 1).getContext("webgl2", { alpha: true, antialias: false, depth: false, stencil: false, premultipliedAlpha: false });
                    if (gl !== null) {
                        camera_readback.texture = gl.createTexture();
                        gl.bindTexture(gl.TEXTURE_2D, camera_readback.texture);
                        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                        camera_readback.framebuffer = gl.createFramebuffer();
                        camera_readback.pack_buffer = gl.createBuffer();
                    }
                    camera_readback.gl = gl;
                }
                const gl = camera_readback.gl;
                if (gl === null) {
                    camera_readback.result = "no WebGL2 OffscreenCanvas";
                    camera_readback.is_usable = false;
                } else {
                    const upload_start_time = performance.now();
                    gl.bindTexture(gl.TEXTURE_2D, camera_readback.texture);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, camera_readback.framebuffer);
                    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, camera_readback.texture, 0);
                    const framebuffer_is_complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
                    if (!framebuffer_is_complete) {
                        camera_readback.result = "framebuffer incomplete";
                        camera_readback.is_usable = false;
                    } else {
                        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, camera_readback.pack_buffer);
                        if (camera_readback.pack_buffer_byte_count !== byte_count) {
                            gl.bufferData(gl.PIXEL_PACK_BUFFER, byte_count, gl.STREAM_READ);
                            camera_readback.pack_buffer_byte_count = byte_count;
                        }
                        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, 0);
                        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
                        const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
                        gl.flush();
                        const upload_milliseconds = performance.now() - upload_start_time;
                        const wait_start_time = performance.now();
                        const generation = camera.generation;
                        camera.frame_is_in_flight = true;
                        readback_is_started = true;
                        const readback_finish = () => {
                            const status = gl.clientWaitSync(fence, 0, 0);
                            const is_done = status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED;
                            if (!is_done && status !== gl.WAIT_FAILED) setTimeout(readback_finish, 1);
                            else {
                                gl.deleteSync(fence);
                                let buffer = null;
                                while (buffer === null && camera_buffer_pool.length > 0) {
                                    const pooled = camera_buffer_pool.pop();
                                    if (pooled.byteLength === byte_count) buffer = pooled;
                                }
                                if (buffer === null) buffer = new ArrayBuffer(byte_count);
                                gl.bindBuffer(gl.PIXEL_PACK_BUFFER, camera_readback.pack_buffer);
                                gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, new Uint8Array(buffer));
                                gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
                                let readback_is_usable = status !== gl.WAIT_FAILED && gl.getError() === gl.NO_ERROR;
                                if (!readback_is_usable) camera_readback.result = "readback failed";
                                const camera_is_unchanged = generation === camera.generation && camera.video === source;
                                const needs_check = readback_is_usable && camera_is_unchanged && camera_readback.checked_size !== `${width}x${height}`;
                                if (needs_check) {
                                    readback_is_usable = camera_readback_check(source, width, height, buffer);
                                    if (readback_is_usable) camera_readback.checked_size = `${width}x${height}`;
                                }
                                const SMOOTHING = 0.1;
                                camera_readback.upload_milliseconds += SMOOTHING * (upload_milliseconds - camera_readback.upload_milliseconds);
                                camera_readback.wait_milliseconds += SMOOTHING * (performance.now() - wait_start_time - camera_readback.wait_milliseconds);
                                camera_readback.result = `${camera_readback.check_result}; upload ${camera_readback.upload_milliseconds.toFixed(1)} ms, wait ${camera_readback.wait_milliseconds.toFixed(1)} ms`;
                                camera.frame_is_in_flight = false;
                                if (!readback_is_usable) camera_readback.is_usable = false;
                                if (camera_is_unchanged) {
                                    if (readback_is_usable) camera_frame_send(buffer, "gl readback", width, height, is_still);
                                    else camera_image_data_send(source, width, height, is_still);
                                }
                            }
                        };
                        setTimeout(readback_finish, 1);
                    }
                }
            } catch (error) {
                camera_readback.result = `threw ${error}`;
                camera_readback.is_usable = false;
            }
        }
        if (!readback_is_started) camera_image_data_send(source, width, height, is_still);
    };
    const camera_status_send = status => render_send({ kind: "camera_status", status });
    const camera_send = () => {
        const video = camera.video;
        const has_frame = video !== null && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0;
        if (has_frame && camera.frame_is_new && !camera.frame_is_in_flight) {
            camera.frame_is_new = false;
            const is_still = camera.still_is_from_video;
            camera.still_is_from_video = false;
            camera_write(video, video.videoWidth, video.videoHeight, is_still);
            if (!camera.is_running) {
                camera.is_running = true;
                camera_status_send(camera_status.running);
            }
        }
    };
    const camera_stop = () => {
        camera.generation += 1;
        if (camera.stream !== null) for (const track of camera.stream.getTracks()) track.stop();
        if (camera.video !== null) {
            camera.video.srcObject = null;
            camera.video.remove();
        }
        camera.stream = null;
        camera.track = null;
        camera.video = null;
        camera.is_running = false;
        camera.is_front_facing = false;
        camera.frame_is_new = false;
        camera.still_is_from_video = false;
    };
    const camera_start = () => {
        camera_stop();
        const generation = camera.generation;
        const status_set = status => { if (generation === camera.generation) camera_status_send(status); };
        const media_devices = navigator.mediaDevices;
        const has_frame_callback = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
        if (media_devices === undefined || media_devices.getUserMedia === undefined || !has_frame_callback) status_set(camera_status.not_available);
        else media_devices.getUserMedia({
            video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
            audio: false,
        }).then(stream => {
            if (generation !== camera.generation) {
                for (const track of stream.getTracks()) track.stop();
            } else {
                camera.stream = stream;
                camera.track = stream.getVideoTracks()[0];
                camera.is_front_facing = camera.track.getSettings().facingMode === "user";
                camera.track.addEventListener("ended", () => status_set(camera_status.not_available));
                const video = document.createElement("video");
                video.muted = true;
                video.playsInline = true;
                video.style.cssText = "position: fixed; left: 0; top: 0; width: 1px; height: 1px; opacity: 0; pointer-events: none;";
                video.srcObject = stream;
                container.append(video);
                camera.video = video;
                const on_frame = () => {
                    camera.frame_is_new = true;
                    camera_send();
                    if (camera.video === video) video.requestVideoFrameCallback(on_frame);
                };
                video.requestVideoFrameCallback(on_frame);
                return video.play();
            }
        }).catch(error => {
            const is_denied = error.name === "NotAllowedError" || error.name === "SecurityError";
            status_set(is_denied ? camera_status.permission_denied : camera_status.not_available);
        });
    };
    const camera_still_take = () => {
        const generation = camera.generation;
        const still_from_video = () => { if (generation === camera.generation) camera.still_is_from_video = true; };
        const has_image_capture = typeof ImageCapture !== "undefined" && camera.track !== null;
        if (!has_image_capture) still_from_video();
        else {
            const image_capture = new ImageCapture(camera.track);
            image_capture.getPhotoCapabilities().then(capabilities => {
                const still_long_side_max = 4032;
                const settings = {};
                const width_max = capabilities.imageWidth?.max ?? 0;
                const height_max = capabilities.imageHeight?.max ?? 0;
                const shrink = Math.min(1, still_long_side_max / Math.max(width_max, height_max, 1));
                if (width_max > 0) settings.imageWidth = Math.round(width_max * shrink);
                if (height_max > 0) settings.imageHeight = Math.round(height_max * shrink);
                return image_capture.takePhoto(settings);
            }).then(blob => createImageBitmap(blob)).then(bitmap => {
                if (generation === camera.generation) camera_write(bitmap, bitmap.width, bitmap.height, true);
                bitmap.close();
            }).catch(error => {
                console.warn("takePhoto failed, so the still is a video frame:", error);
                still_from_video();
            });
        }
    };

    const offscreen_rendering_is_supported = (() => {
        let is_supported = typeof OffscreenCanvas !== "undefined" && "transferControlToOffscreen" in HTMLCanvasElement.prototype;
        if (is_supported) {
            try {
                is_supported = new OffscreenCanvas(1, 1).getContext("webgl2", WEBGL2_ATTRIBUTES) !== null;
            } catch {
                is_supported = false;
            }
        }
        return is_supported;
    })();
    const start_message = { canvas: null, main_time_origin: performance.timeOrigin, viewport: viewport_read(), preferences: preferences_read() };
    if (offscreen_rendering_is_supported) {
        const offscreen = canvas.transferControlToOffscreen();
        const worker = new Worker(import.meta.url, { type: "module", name: "render thread" });
        worker.onmessage = ({ data }) => page_receive(data);
        worker.onerror = e => error_show(`render thread: ${e.message} (${e.filename}:${e.lineno})`);
        render_send = (message, transfer) => { if (!has_failed) worker.postMessage(message, transfer ?? []); };
        worker.postMessage({ ...start_message, kind: "render", canvas: offscreen }, [offscreen]);
    } else {
        console.warn("WebGL2 in an OffscreenCanvas is not available, so frames render on the main thread.");
        let receive = null;
        const waiting_messages = [];
        render_send = message => {
            if (!has_failed && receive !== null) receive(message);
            if (!has_failed && receive === null) waiting_messages.push(message);
        };
        receive = await render_side_start({ ...start_message, canvas, post: message => page_receive(message) });
        if (receive !== null) for (const message of waiting_messages) receive(message);
        waiting_messages.length = 0;
    }

    const viewport_send = () => render_send({ kind: "viewport", viewport: viewport_read() });
    new ResizeObserver(viewport_send).observe(canvas);
    window.addEventListener("resize", viewport_send);
    matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener("change", viewport_send);

    for (const entry of preference_queries) entry.query.addEventListener("change", () => render_send({ kind: "preferences", flags: preferences_read() }));

    const window_focus_send = () => render_send({ kind: "window_focus", is_focused: document.hasFocus() && (document.activeElement === canvas || document.activeElement === text_input) });
    for (const target of [window, canvas, text_input]) {
        target.addEventListener("focus", window_focus_send);
        target.addEventListener("blur", window_focus_send);
    }
    window_focus_send();
    window.addEventListener("blur", () => render_send({ kind: "keys_release" }));

    // NOTE(felix): Must match Platform_Result and Platform_Gesture_Action in base.h.
    const platform_result = { done: 1, cancelled: 2, failed: 3 };
    const gesture_action = { copy_image: 0, save_file: 1 };
    const gesture_rectangles = [null, null];
    let gesture_action_pressed = -1;
    let clipboard_image_resolve = null;
    let offered_file = null;
    const clipboard_image_result_send = (result, error) => {
        if (error !== undefined) console.warn("clipboard image write refused:", error);
        render_send({ kind: "clipboard_image_result", result });
    };
    const file_save_result_send = (result, error) => {
        if (error !== undefined && result === platform_result.failed) console.warn("file save failed:", error);
        render_send({ kind: "file_save_result", result });
    };
    const result_from_error = error => error?.name === "AbortError" ? platform_result.cancelled : platform_result.failed;
    const gesture_action_at = position => gesture_rectangles.findIndex(r => r !== null && r.left <= position.x && position.x < r.right && r.top <= position.y && position.y < r.bottom);
    const gesture_action_run = action => {
        if (action === gesture_action.copy_image) {
            const can_write = typeof ClipboardItem !== "undefined" && navigator.clipboard?.write !== undefined;
            if (can_write) {
                const blob = new Promise(resolve => { clipboard_image_resolve = resolve; });
                navigator.clipboard.write([new ClipboardItem({ "image/png": blob })])
                    .then(() => clipboard_image_result_send(platform_result.done))
                    .catch(error => clipboard_image_result_send(platform_result.failed, error));
            } else clipboard_image_result_send(platform_result.failed, "no ClipboardItem");
        }
        if (action === gesture_action.save_file && offered_file !== null) {
            const file = offered_file;
            const can_share = navigator.canShare?.({ files: [file] }) === true;
            if (window.showSaveFilePicker !== undefined) {
                window.showSaveFilePicker({ suggestedName: file.name })
                    .then(async handle => {
                        const writable = await handle.createWritable();
                        await writable.write(file);
                        await writable.close();
                        file_save_result_send(platform_result.done);
                    })
                    .catch(error => file_save_result_send(result_from_error(error), error));
            } else if (can_share) {
                navigator.share({ files: [file] })
                    .then(() => file_save_result_send(platform_result.done))
                    .catch(error => file_save_result_send(result_from_error(error), error));
            } else {
                const a = document.createElement("a");
                a.href = URL.createObjectURL(file);
                a.download = file.name;
                a.click();
                setTimeout(() => URL.revokeObjectURL(a.href), 0);
                file_save_result_send(platform_result.done);
            }
        }
    };

    const pointer_position = e => {
        const rect = canvas.getBoundingClientRect();
        hover_is_supported = e.pointerType !== "touch";
        return { x: (e.clientX - rect.left) * devicePixelRatio, y: (e.clientY - rect.top) * devicePixelRatio, hover_is_supported };
    };
    canvas.addEventListener("pointermove", e => render_send({ kind: "mouse_move", ...pointer_position(e) }));
    canvas.addEventListener("pointerdown", e => {
        gesture_action_pressed = gesture_action_at(pointer_position(e));
        canvas.setPointerCapture(e.pointerId);
        render_send({ kind: "mouse_down", button: e.button, ...pointer_position(e) });
        if (text_input_is_active) {
            e.preventDefault();
            text_input.focus({ preventScroll: true });
        }
    });
    const mouse_up = e => render_send({ kind: "mouse_up", button: Math.max(e.button, 0) });
    canvas.addEventListener("pointerup", e => {
        const action = gesture_action_at(pointer_position(e));
        if (action >= 0 && action === gesture_action_pressed) gesture_action_run(action);
        gesture_action_pressed = -1;
        mouse_up(e);
    });
    canvas.addEventListener("pointercancel", mouse_up);
    for (const target of [canvas, text_input]) target.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("touchstart", e => e.preventDefault(), { passive: false });
    document.addEventListener("selectstart", e => { if (e.target !== text_input) e.preventDefault(); });
    canvas.addEventListener("wheel", e => {
        const has_focus = document.activeElement === canvas || document.activeElement === text_input;
        if (has_focus) {
            e.preventDefault();
            render_send({ kind: "scroll", x: e.deltaX, y: e.deltaY });
        }
    }, { passive: false });

    text_input.addEventListener("input", e => {
        if (text_input_is_active && e.isComposing) {
            const value = text_input.value;
            const caret = new TextEncoder().encode(value.slice(0, text_input.selectionEnd)).length;
            render_send({ kind: "composition", text: value, caret });
        }
        if (text_input_is_active && !e.isComposing) {
            const text = text_input.value;
            text_input.value = "";
            render_send({ kind: "text_commit", text });
        }
    });
    text_input.addEventListener("compositionend", () => {
        if (text_input_is_active) {
            const text = text_input.value;
            text_input.value = "";
            render_send({ kind: "text_commit", text });
        }
    });

    const key_down = e => {
        const is_composing = e.isComposing || e.keyCode === 229;
        const is_command = e.metaKey || (e.ctrlKey && !e.altKey);
        const is_paste_key = is_command && e.code === "KeyV";
        const is_in_text_input = e.target === text_input;
        const is_one_character = [...e.key].length === 1;
        const sends_code = !is_composing && !is_paste_key;
        const sends_text = !is_composing && !is_in_text_input && is_one_character && !is_command;
        render_send({ kind: "key_down", code: sends_code ? e.code : null, text: sends_text ? e.key : null });
        const default_edits_text_input = is_command || e.key === "Enter" || e.key === "Tab";
        if (is_in_text_input && !is_composing && !is_paste_key && default_edits_text_input) e.preventDefault();
    };
    const key_up = e => render_send({ kind: "key_up", code: e.code });
    canvas.addEventListener("keydown", key_down);
    text_input.addEventListener("keydown", key_down);
    canvas.addEventListener("keyup", key_up);
    text_input.addEventListener("keyup", key_up);
    document.addEventListener("paste", e => {
        if (document.activeElement === canvas || document.activeElement === text_input) {
            e.preventDefault();
            render_send({ kind: "paste", text: e.clipboardData.getData("text/plain") });
        }
    });
}

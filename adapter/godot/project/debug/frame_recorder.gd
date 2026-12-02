extends Node
## Records the game's own viewport while on, to catch what one screenshot misses (a flicker, a chunk black for a few
## frames): R toggles it. Each recording is a folder `<dir>/rec_NNN/` of half-size PNGs, one a frame, and
## `poses.jsonl` (frame, camera position, yaw, pitch, the terrain's chunk counts as the marks give them), so a frame can be replayed
## with bench.gd (`--cam_pos`, `--pitch`, `--yaw`). Reading the viewport back stalls the GPU each frame: the frame rate
## drops while recording.

var dir := ""
var camera: Camera3D = null
var player: Node = null  # its yaw and pitch
var terrain: Node = null
var recording := false
var index := 0
var frame := 0
var folder := ""
var poses: FileAccess = null


func setup(p_dir: String, p_player: Node, p_camera: Camera3D, p_terrain: Node) -> void:
	dir = p_dir
	player = p_player
	camera = p_camera
	terrain = p_terrain
	while DirAccess.dir_exists_absolute("%s/rec_%03d" % [dir, index]):
		index += 1


func toggle() -> void:
	recording = not recording
	if recording:
		folder = "%s/rec_%03d" % [dir, index]
		index += 1
		DirAccess.make_dir_recursive_absolute(folder)
		poses = FileAccess.open(folder + "/poses.jsonl", FileAccess.WRITE)
		frame = 0
		print("frame_recorder: recording to %s" % ProjectSettings.globalize_path(folder))
	else:
		poses = null
		print("frame_recorder: stopped after %d frames" % frame)


func _process(_delta: float) -> void:
	if not recording:
		return
	var image := get_viewport().get_texture().get_image()
	image.resize(image.get_width() / 2, image.get_height() / 2, Image.INTERPOLATE_BILINEAR)
	image.save_png("%s/frame_%05d.png" % [folder, frame])
	var t := camera.global_transform
	# As the marks: relative to the world origin (bench --cam_pos), the player's yaw and pitch.
	var pos: Vector3 = t.origin + (terrain.get_render_offset_m() if terrain else Vector3.ZERO)
	var pose := {"frame": frame, "process_frame": Engine.get_process_frames(), "usec": Time.get_ticks_usec(),
		"cam_pos": [pos.x, pos.y, pos.z], "yaw_deg": rad_to_deg(player.yaw), "pitch_deg": rad_to_deg(player.pitch)}
	if terrain:
		pose["chunks"] = terrain.get_debug_stats().get("chunks", {})
	poses.store_line(JSON.stringify(pose))
	frame += 1

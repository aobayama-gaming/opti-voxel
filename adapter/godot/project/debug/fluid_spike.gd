extends Node
## The fluid's GPU pool check (FluidSpike, src/fluid_check.cpp): a world's fluid octree, its apron pass on the GPU
## against the CPU's. Needs a GPU (not --headless). Run:
##   tools/fluid_test.sh            (or: godot --path project res://debug/fluid_spike.tscn -- --out=x.json)
## Args: --world=<world file> (default res://worlds/tiny.world.json), --out=<json>

var args := {}


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--"):
			var kv: PackedStringArray = a.substr(2).split("=", true, 1)
			args[kv[0]] = kv[1] if kv.size() > 1 else "true"
	# One frame first, so the engine has finished starting up.
	await get_tree().process_frame
	var spike = ClassDB.instantiate("FluidSpike")
	add_child(spike)
	var options := {}
	if args.has("world"):
		options["world"] = args["world"]
	var report: Dictionary = spike.run(options)
	print("FLUID: ", JSON.stringify(report))
	if args.has("out"):
		var f := FileAccess.open(args["out"], FileAccess.WRITE)
		if f == null:
			push_error("fluid_spike: can't write %s (%s)" % [args["out"], error_string(FileAccess.get_open_error())])
			get_tree().quit(1)
			return
		f.store_string(JSON.stringify(report, "  "))
		f.close()
	print("BENCH: done")
	spike.queue_free()
	await get_tree().process_frame
	get_tree().quit(0 if report.get("ok", false) else 1)

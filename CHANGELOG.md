# Changelog

All notable changes to Kinema are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Optimize Motion takes fewer iterations on the arm6 reference jobs with
  free pacing along a line. The existing solver settings still apply to
  blends, obstacle avoidance, jobs with a TCP speed limit and lines that
  need an eased start because the Root is enlarged (#207).

### Fixed

- When one robot follows a workpiece carried by another, Live IK and Bake IK
  now solve the carrying robot first. The follower sees the current grip
  pose even on frame jumps and renders. Cycles name the robots involved (#109).
- PyRoki Live IK and Find Solutions can follow reachable poses on short
  chains such as the Unitree Go2 leg and Dex5 finger. The arm singularity
  penalty could leave the leg stationary or pull the finger away (#268).
- Generate Motion preserves animation between disjoint jobs and on neighbouring
  IK switch frames. A first Linear move no longer overrides earlier FK poses.
  Hand-keyed held and off-chain joints retain their curves, and Generate refuses
  blocked channels before removing keys (#228).

## [0.7.0] - 2026-12-29

### Added

- **Animation takes** in Motions keep authored and edited Actions alongside
  the working job. **Edit Copy** makes a separate take for curve editing.
  **Return to Job** restores playback. **Key All** on a job laid out as NLA
  strips keys the job directly so one or two poses work across frame changes.
- **Teach Waypoint** in Joints (FK) records the current pose, with options to
  key all joints or update a waypoint at an unambiguous motion endpoint.
  **Waypoints from Selected Keys** captures authored joint poses and can connect
  them at the original scene frames without changing playback. Key All warns
  when Live IK can override joint keys (#226).
- **Generate Motion** asks before replacing hand-keyed poses or edited joint and
  IK curves (#224). Cancel to keep animating by hand, or choose Replace Keys to
  rebuild from the motions. Unchanged jobs with a saved fingerprint need no prompt.
  Older files may prompt on the first regeneration. Direct script calls skip the dialog.
- **Blend and Stop per motion** (#205), for Optimize Motion. Within a motion's Blend radius
  of its end waypoint, a line doesn't hold the tool, and it is held to the slower motion's
  mean speed at least, or the TCP Speed Limit where lower, as nearly as the frames allow, so
  it cuts the corner into the next motion instead of slowing for it;
  on the waypoint's frame it is within the radius. A blend is held to half the shorter of
  the two motions, and there is none at the job's last waypoint or before a hold or a gap.
  Stop brings the tool to rest on the waypoint, on the object for one on an object that
  moves. The Motion Check frees a line within a blend, says how close the tool passed, and
  flags a tool outside the blend on the waypoint's frame and a stop it doesn't rest at.
  A line that runs a joint into its limit only inside the blend at its end isn't refused.
  Neither setting can be keyed: the job is planned from one reading of each.
  A new motion starts with the preferences' Blend Radius, 0 by default, and
  `kinema.api.add_motion` takes `blend` and `stop`. On a test arm, within 15 frames of a
  corner between two lines, blending by 20 mm kept the tool at 0.132 m/s at the slowest,
  where meeting the corner slowed it to 0.013, and its acceleration peaked at 1.17 m/s²,
  where it peaked at 1.79. Where a line meets a joint move that swings away, which Optimize
  Motion already comes to rest for, a blend keeps the tool moving at the cost of more
  acceleration. Generate Motion keys no blend, and of Stop only the joint keys at the waypoint,
  flat (#180); its keys stay current when a blend changes, and need
  Generate Motion again when Stop does, for the joints Optimize Motion holds.
- **The tool in the Motion Check** (#169). Under each move, the tool's fastest speed and its
  acceleration on the move's first and last frames, with the hardest inside it where that is
  harder, moving and turning, measured as Trace Tool measures them in the robot's own
  space. And a **TCP Speed Limit**, in Motion Limits: a linear move whose tool goes faster
  is flagged with the frame, as a controller holds a linear move to its programmed speed.
  Optimize Motion's estimate of the frames a move needs counts it too.
- **A Flange bone** (#162) between the last joint and the tool bone, marking the robot's
  mounting flange: the description's `tool0`, or `flange` turned Z out of the face, or the
  last joint's link frame where there is neither. A fresh import puts the tool bone on it,
  so a tool offset of zero is the Flange, and Edit Tool and Update Tool take it as the tool
  bone's parent. It is drawn as a disc in the flange face, fixed to its joint, in the *Tool*
  bone collection, and has a row in the Bones panel. It is not a joint, so the Joints panel,
  IK, waypoints and the Motion Check leave it out. An external axis on the tool mounts on
  it. It is built with Create Tool Bone off too, so a tool bone added later goes on it. Rigs
  built before it have none and are unchanged.
- **glTF Up Axis** (#153), in Import Options. A `.glb` or `.gltf` mesh is read **Z-up** by
  default: its coordinates as they are, as RViz on Jazzy and Kilted and Gazebo read them,
  and as kinema_catalog writes them. **Y** keeps the glTF specification's Y-up, which
  Blender's exporter writes by default and RViz reads from Lyrical on. Nothing in a file
  says which it is, and the wrong choice turns each mesh 90° about X. Until now Kinema read
  every glTF mesh, `.glb` or `.gltf`, as Y-up, so a description whose glTF meshes are Y-up
  needs **Y** set.
- **Resolve Overlaps** (#133), in the Motions panel, under a line naming the motions that
  overlap, and `kinema.api.resolve_overlaps`. It moves each motion that starts before the
  one ahead of it ends later, with every motion after it, so they run one after another,
  each as long as it was. Where it starts at another waypoint, the joint move across gets
  as few frames as the joints' speed and acceleration limits allow on Blender's default
  eased keys, from the joint values Generate Motion keys at its ends; a joint with no speed limit is kept under what the
  Motion Check calls a jump. An overlap made in the NLA editor is resolved from where its
  strip plays.

- **Studio Look** (#107), in Robot Settings and optional on the quick bar. One click lights the
  scene with an HDRI that ships with Blender, ray traces it in EEVEE, puts a floor under
  the robots that catches their shadows and fades into a plain backdrop, and switches the
  viewports to Rendered. The HDRI is packed into the .blend. The scene's own world is left
  as it was, each scene gets a world and a floor of its own, and one Ctrl+Z undoes it.
- **Catalog Folder** (#105), in the preferences: a clone of kinema_catalog, or its release
  zips unpacked side by side. **Search Catalog…** lists its `catalog.json`, with each
  entry's kind, a robot's category (arm, dual arm, mobile, mobile manipulator, quadruped,
  humanoid), its format, its tags and its licence; an end effector or a hand has no
  category. A row is named with what it is and its format, *Universal Robots UR5e (arm ·
  xacro)*, so typing a category or a kind in the search narrows it (#173). It reads schema
  version 2 (kinema_catalog #34), including MJCF models and URDF or xacro entries
  that name a flange, tool mount or tool centre point (#232).
  The pick is imported from the folder, with its entry's
  xacro arguments. Packages are looked for across the catalog's submodules, and a
  submodule not yet cloned says how to clone it. **Add to Asset Browser** registers the
  folder as an Asset Library. Entries are checked against kinema_catalog's schema; one
  that fails is left out, and the preferences say why. A path an entry names must stay in
  the catalog, its symbolic links and junctions followed: one that leads out isn't
  read, and the pick says so (#213).
- **Trace Tool** (#87), in the Motions panel. It plays the frames as playback does and
  keeps the tool's path in an empty, to compare a job before and after Optimize Motion:
  - the tool's pose on every frame, in its own frame, with quaternion rotations;
  - its speed, acceleration, angular speed and angular acceleration, keyed in real units
    for the Graph Editor;
  - every non-mimic joint's angle, or position, speed and acceleration, as playback has
    the joint, linear moves included (#195). The joint curves and the tool's speeds take
    the trace's colour.
    **Graph Editor** selects the robot's shown traces with it, taking it from Pose Mode
    to Object Mode, so their curves are listed beside the joints';
  - a motion path in the trace's own colour, with a dot a frame.

  Traces keep their keys when the job changes. The panel lists them, and removing one
  deletes its empty. It can also go on the quick bar.

  **Optimize Motion traces the job before and after** (#196), with **Trace Before and
  After** on, in the Collision panel and on by default. The pair is kept once the new keys
  are written, and the next Optimize replaces it in place, colours kept; an Optimize that
  writes nothing adds or replaces no trace.
- **Mimic joints move** (#104). A URDF `<mimic>` joint, such as a parallel gripper's
  second finger, now gets a bone, and its link's meshes ride on it. A driver moves it from
  the joint its `<mimic>` names (`multiplier * value + offset`), so it is right in FK, IK,
  playback, bakes and renders with nothing of Kinema's running. It follows where that
  joint stands, as Blender's own limit holds it, so a limit partway down a chain of mimics
  holds too. The bone is locked, kept in the Mechanism collection, and left out of the
  joint sliders, Key All and `kinema.api`'s joints. A mimic between two joints, such as a
  palletizer's parallelogram, moves the joints below it in NumPy IK too. The Motion Check
  measures it against its own limits and speed, and Load Joint Limits reaches it. A rig
  with an external axis writes it back to PyRoki as a `<mimic>` of the actuated joint at
  the end of its chain. A mimic of a joint that isn't there is named in a warning at
  import. The Tool bone still goes on the arm's `tool0`. A rig built before keeps its
  mimic joints without bones; import it again to give them bones.
- **Auto Configuration** (#103). While live IK tracks the target, a solve that misses
  it runs a configuration search: where it finds another configuration that reaches the
  target, the arm switches to the nearest; where it finds none, nothing changes and the
  quick bar says the target is out of reach. It tries 12 starting points, fewer than
  Find Solutions' 40, so a configuration it misses can still be there to find. A rig
  whose PyRoki solver is still to be built searches once it is. Snap to Tool, in the
  quick bar, can be pressed only while the target is off the tool.
- **`kinema.api`, for scripts and other add-ons** (#102). A versioned module that won't change
  under them: the rigs in a scene, their joints and limits, the tool and where it is,
  and joint values read and set; a tool pose solved for, its clearance from the
  obstacles, and whether it is reachable, within limits and clear, all without moving
  the rig; capsules, and obstacles read, added and removed; waypoints and motions read,
  added and removed, an IK target added, and the job generated and checked. The README's
  *Scripting Kinema* says how another extension finds it, with a job taught from a script.
- **A robot's description kept relative to the .blend** (#92). Where the description is in
  the .blend's folder or under it, saving keeps its path relative to the .blend as well, so a
  project folder copied or moved as a whole, to another machine too, reads the description
  beside it with nothing to locate. A .blend moved on its own still finds it where it was.
  Blender's *Default To: Relative Paths* preference, off, keeps the absolute path only.
- **Locate Description…** (#92). Where a rig's description file is missing -- the .blend
  opened on another machine, or the folder moved -- the Kinema panel says so and offers
  to point the rig at it again. The file must describe the same robot, by its joints and
  links, their frames at rest and the chain, or it is refused with what differs; position,
  speed and effort limits that differ are listed, and the rig keeps its own. The next solve
  builds from the new file, without reopening the .blend.
- **Retime a motion from the NLA editor** (#96), with the job on the NLA. Each motion's strip is on a *Kinema
  Motions* track of its own, so each can be moved or scaled. The next
  Generate or Motion Check takes the new frames into the Motions list, and Generate lays the
  job out at them.
- **The job on the NLA, one strip per motion** (#96), with **Job as NLA Strips** on in the
  add-on's preferences; it is off by default, and the job's keys stay in the active action.
  Generate Motion then lays the job out as a strip per motion, named after it, over a *Kinema Job* track with the pauses, the bridging
  joint moves, and *Before* and *After* strips for what is animated outside the job. They
  all show one action, so the robot plays exactly as before, hand keys included; keys set
  by hand since are moved into it on the next Generate. Bake IK writes a *Kinema Baked* strip above the
  job over the baked range and leaves the job's keys as they were; a bake over an earlier
  one goes above it, and the next Generate with the job on the NLA mutes the bakes it
  replaces.
- **Add External Axis previews where the TCP will be** (#149). For an axis on the tool, the
  dialog draws the TCP where OK will put it, as a bright triad, and where it is now, as a
  faint one. They follow the offset fields as you edit them, slider drags included, and
  are drawn as the arm stands. An axis whose limits leave out zero starts at its nearer
  stop once added, and the preview now shows what it carries there too: the TCP, the
  carriage, the robot's ghost and the "robot moves onto it" line, which assumed zero.
- **Waypoints relative to an object.** A waypoint's **Relative To** field makes it relative to
  a workpiece or a fixture, and its marker is parented to that object without an inverse,
  as Blender's Shift+Ctrl+P does; that operator works on a marker too. The job follows
  the object as it is moved or animated: each waypoint is met where the object has it,
  its joints walked there from the taught ones; a linear move keeps to its line on the
  object, and a hold stays on it, every frame. The Motion Check and Optimize Motion follow
  it too. Changing the field keeps the waypoint where it is, and Record goes on relative
  to what the highlighted waypoint is. Deleting the object puts its waypoints back where
  they were taught, relative to the robot.
- **glTF meshes** (`.glb`, `.gltf`) in a description, visual or collision, as kinema_catalog
  writes them. Each lands where the same mesh as `.stl` does, with its node placement, its
  materials and its normals, whatever the scene's unit scale; the file's empties are
  dropped, and a mesh it uses twice comes in twice. A skinned or animated file is refused,
  saying so, since a link's mesh moves only with its link.
- **Motion Check**, under the waypoints. Generate Motion now ends by playing the job through
  once, solved as playback solves it, and lists each move with what went wrong:
  - a linear move's worst distance from its line, and how far the tool turned off the
    shortest turn;
  - a joint that reached its limit;
  - the fastest joint against its velocity limit;
  - the hardest-accelerating joint against its acceleration limit, measured at the waypoints
    too, where a linear move changes speed at once;
  - a joint that jumped more than a radian (or 25 cm) in one frame, which is how a
    configuration flip shows.

  **Check Again** re-runs it after the curves have been edited by hand. The panel says when
  the waypoints have changed since the check, and a job it can't measure, on a rig with no
  TCP, is reported as unchecked rather than clean.
- **Acceleration limits are checked,** beside speed. Each joint's acceleration at the frame
  on screen is measured from its curve, or from the frames live IK was seen at, and flagged
  the way its speed is: on its slider in **Joints (FK)**, in the panel, and in the viewport.
  - **Load Joint Limits…** reads acceleration, jerk and effort from a `joint_limits.yaml`,
    as well as velocity, kind by kind. URDF has no field for acceleration, so this is where
    it comes from.
  - Effort also comes from a URDF's `<limit effort>` and an MJCF joint's
    `actuatorfrcrange`.
  - Jerk and effort are kept on each joint and listed, not checked.
- **Compiled solvers are kept on disk,** in JAX's compilation cache under Kinema's own user
  folder. While a robot's IK solver is kept there, a new Blender session loads it instead of
  compiling it again. Add IK on a UR5e went from 5.7 s to 2–3 s on a desktop, and from 2–3 s
  to near-instant on a laptop.
  - **Keep Compiled Solvers** in the preferences turns it off, from the next start.
    **Clear** empties the folder.
  - The folder is trimmed back to 256 MB at the start of each session, oldest solvers
    first.
  - The vendored jaxls is patched so that this can work. It ordered its cost groups by text
    that carried memory addresses, so the same problem could trace to a differently ordered
    program in each session and miss what was kept. It now orders them by name.
- **Graph Editor**, in Joints (FK) (#53). One click shows the robot's joint curves in a
  Graph Editor:
  - it reuses one already in the window, or splits one off the bottom third of the 3D
    viewport, keeping the Timeline, or opens one in a window of its own;
  - the robot is made the one selected object, with only its joint bones selected, and
    Only Show Selected is on, so it lists the joint curves and no other object's;
  - the curves are normalised and have sliders, and the sidebar is redrawn during
    playback.

  Each of these is a preference, with a Reset. A Kinema tab in the Graph Editor's sidebar
  sets the view up again, or puts back Blender's defaults.
- **Optimize Motion**, under Generate Motion (#45). It solves the generated job again as one
  motion within every joint's range, top speed and acceleration limit. It keeps the
  waypoints, the configuration taught at each and every linear move's line. It keys every free
  joint, on the chain to the TCP and not held, on every frame with live IK off.
  - A move without the frames to keep within its limits comes out over them by as little as
    the waypoints allow, and the Motion Check says about how many frames it needs.
  - It runs while Blender stays live, and Esc abandons it. The first run for a robot and a
    job length compiles first, for seconds. If the waypoints or the robot change while it
    runs, it writes nothing.
  - A linear move keeps its steady speed along the line; the joint moves either side ease into
    it and out of it.
  - Measured on a KR10 R1100-2 with its own `joint_limits.yaml`: a job with joint 2 at three
    times its acceleration limit came back within every limit, solved in 0.2 s once
    compiled.
  - **It keeps the job as it was** (#197), the latest only, in a copy of its action that
    saving the file keeps. **Revert Optimize** puts back what Optimize wrote: the free
    joints over the job's frames and live IK's switch. Every other key stays, edited since
    or not. **Play Before Optimize** plays the copy in place of the optimized job, and back,
    with the job in the active action or on NLA strips. A Generate Motion that isn't refused
    drops the copy, and every operator that writes or checks the job turns Play Before
    Optimize off first.
- **Collision checking**, in a new Collision panel. The Motion Check measures how close the
  robot comes to the obstacles on every frame, and flags a link that hits one, with the frame.
  - **Fit Capsules** fits up to four capsules round each link's meshes: its collision meshes,
    or what it shows, an attached tool included. Each is fitted as a capsule, its rounded ends
    trimmed to the mesh, not as PyRoki fits one, the least-volume cylinder with its ends
    rounded: on a squat link those stand a whole radius past its faces. On a KR210, fourteen
    for the arm, the forearm's 401 mm in radius at most, where one capsule would be 513 mm. A
    KR120's wrist, 210 mm thick, fitted as one capsule, is 378 mm from end to end, not 579.
    **Clear Capsules** removes them.
  - Capsules fitted by an earlier version of the fit, as in a file saved before it, still
    work, and the panel says "Fitted by an older version: Fit Again".
  - **Capsules per link** sets how many a link gets, 1 to 4, where the automatic choice,
    made by volume, leaves too few.
  - Obstacles are the objects in the scene's *Kinema Obstacles* collection, each a box, a
    sphere or a floor. Each scene has its own.
  - **Show Collision Shapes** draws what the check measures, red where it touches.
  - Where a capsule is further than its radius from where it was against an obstacle on the
    frame before, the check measures between the two frames as well, in up to 16 even parts,
    and reports "between frames 40 and 41". It samples: a capsule moving more than 16 radii
    in a frame, or going out and back within one, can still pass a thin obstacle unseen.
    Optimize Motion still keeps clear on whole frames.
- **Optimize Motion keeps clear of the obstacles.** With capsules fitted, every capsule is
  kept at least **Keep Clear By** (10 mm unless changed) from every obstacle on every frame,
  where the waypoints and lines leave room: the arm goes round. **Avoid Obstacles** turns it
  off.
  - An obstacle that moves, or a robot carried along, is kept clear of where it is on each
    frame.
  - Where the job itself runs into an obstacle, at a waypoint, on a line or at its ends, the
    job stays as taught and within its limits, and the Motion Check names the hit. Where
    going round would take more than the frames allow, it gets as close as the limits let it.
  - A solve that ends without its cost or its gradient having settled, having cut the cost
    by more than 1%, is solved again from where it stopped, up to four times, and the costs'
    corners are rounded, so a step across one isn't thrown away. On a KR120 job past a 1.2 m cube,
    Keep Clear By 10, 20, 30 and 50 mm came out 12, 23, 31 and 52 mm clear, where 10 and 30
    had ended 62 and 34 mm in. With obstacles, solves take about twice as long.
  - With obstacles, the job is solved two ways and the cheaper result kept: as before, and
    with the pull from deep inside an obstacle stronger for the first passes. On 64 arm6 jobs
    past a crate, 3 end inside where 16 did, and none that came out clear before ends inside.
    A frame more, or a waypoint 1 mm over, no longer sends those jobs 90-110 mm in. Solves
    with obstacles take longer again: 7-10 s on the KR120 job, where they took 4-8.
  - A hit it can't avoid changes the move's timing instead: the arm winds back, crosses at
    full speed and passes its waypoint before coming back. A capsule much bigger than its
    link does it; Show Collision Shapes shows one, and Capsules per link gives it more.
  - Where a solve leaves a capsule short of clear on a move, no further out than taught, the
    job is solved once more asking it on that move for no more than it came closest, and the
    move isn't hurried: a lug swept through a post no longer winds its joint back 0.28 rad or
    crosses over its speed limit, and a waypoint taught 8.7 mm from a post, with 50 mm asked,
    is left at the pace it has with Avoid Obstacles off.

- **A linear move into a joint limit is named** (#75). Where a line turns the tool across a
  joint's stop, Generate Motion says which joint and about which frame, and that a joint
  move can get there inside the limits. A hold on an object that moves the tool where a
  joint can't follow is named the same way, with the object. It still generates the job.
  Optimize Motion refuses such a job before compiling, naming the move the same way, since
  no motion within the limits keeps to it. On an arm with a joint to spare, a seven-axis
  arm or one on a rail left to IK (#166), a joint that meets its limit rests there while the
  others keep the tool on the line, so a line the spare joint keeps inside the limits isn't
  named. Where a step still can't be solved, and can be without the limits, the line is
  named the same way. A line such an arm follows is still not checked for a change of
  configuration or turn: it can arrive in any of several.

### Changed

- **Optimize Motion paces linear moves** (#170). It kept the timing Generate Motion gave a
  line, the tool running along it at a steady speed, so it changed direction at the line's
  ends at full speed. It now chooses how far along the line the tool is on each frame,
  keeping it on the line, turned as its place calls for, and going forward. It eases the
  tool into the line and out of it, and keeps it under the TCP Speed Limit where the frames
  allow: where they don't, the Motion Check flags it as before. On arm6, a line that left
  at 5.83 m/s² as Generate Motion keys it, and at 2.94 after Optimize Motion, now leaves at
  0.77, and runs at 0.183 m/s in its middle where it ran 0.129 throughout. The line's ends
  are still met on their frames, and the tool is held to the line between them. A line
  shorter than a millimetre, such as a turn in place, keeps the steady pace. Solves of jobs
  with a linear move take longer: 3 to 4 s where they took 0.9 on arm6 (#207).
- **A linear move's turn is judged along its line** (#170). The Motion Check compared the
  tool's orientation with the turn at the frame's share of the move's time, so a tool on its
  line but ahead of or behind the steady pace read as turned off it. It now compares it with
  the turn at the tool's own place along the line, give or take the tenth of a millimetre a
  tool may stray from it. On the move's first and last frames the tool must be at its
  waypoints, and going back along the line, or back round a turn made in place, is
  flagged. A turn with no line is judged against its nearest point, and a
  tool that stalls on its line is flagged by the joint that stopped it, and the speed it
  makes up afterwards, rather than by its turn.
- **One material per finish** (#106). Each mesh file brings its own copy of its materials,
  so a UR5e arrived with 20 materials for its 4 finishes. Materials are now one material
  across a robot's links when their files gave them the same name, read from the file, so
  Blender's `URBlue.003` is the file's `URBlue`, and their settings, nodes and pictures
  match. Recolouring one recolours the robot. A name a file gave that ends in digits, as
  `Paint.100`, is kept. Materials a file gives one name, or that the glTF importer makes
  twice for vertex colours, stay apart. Two robots imported into one file keep their own.
- **The TCP bone is the Tool bone** (#103). A robot imported now has a bone, and a bone
  collection, called Tool, and the sidebar and messages say tool where they said TCP:
  Edit Tool…, Create Tool, Move Tool to Active Bone. A rig saved before keeps its TCP
  bone, which Kinema finds as before. Operator and property names are unchanged.
- **The Kinema tab, laid out like Blender's own sidebar** (#103). A quick bar of the
  buttons used all the time comes first -- Live IK, Configurations, Auto Config, Rest
  Pose, Snap to Tool, Record, Generate, Motion Check and Graph Editor, chosen and ordered
  in the preferences. Target (IK) is in sections, Target, Configuration and IK Solver
  Statistics. Joints (FK) has Rest Pose above its sliders and Key All below them. Motions
  has Generate, Check, Optimize and Bake to Keyframes in a box, then Graph Editor, and
  what the Motion Check found, which no longer has a panel of its own. Joints,
  Target (IK), Waypoints and Motions are panels of their own, to drag,
  collapse and pin; what is set once for the robot sits under Robot Settings, and what is
  Kinema's -- importing, and the solver -- under Kinema Settings, last. The Bones,
  Waypoints and Motions lists show every row, so the mouse wheel over one scrolls the
  sidebar instead of stopping on it.
- **Waypoints are poses; motions are the moves between them**
  ([#96](https://github.com/ebgenius/kinema/issues/96)). A motion, in the new Motions list,
  goes from one waypoint to another, Joint or Linear, with its own start and end frame, as
  an NLA strip has. One waypoint can end one motion and start another, and a motion is
  retimed without touching its poses.
  - Record on a later frame still adds the move from the last waypoint recorded, so a job
    is taught as before.
  - The job runs in frame order. A gap at one waypoint holds there; a gap to another gets
    a joint move across it, and a warning. Motions that overlap generate nothing until one
    is moved.
  - A file saved before motions opens with its waypoints' frames and moves as motions, and
    plays as it did.
- **The panels keep the robot while something else is selected,** in Object Mode: the one
  they last showed, or the scene's only robot. Before, selecting a fixture, to make it an
  obstacle say, took them away. The robot's name is marked *Not selected* meanwhile.
- **Velocity Limits is now Motion Limits,** with **Speed**, **Acceleration** and **Not
  Checked** sub-panels. **Ignore Velocity Limits** is now **Ignore Motion Limits**, and a
  file saved with it ticked keeps it.
- **An ignored rig is no longer measured.** Its limits are listed, greyed out, without its
  curves being read or its poses recorded. Unticking Ignore starts its history afresh, so a
  pose from before the rig was ignored is never measured against.
- **The motion-limit check is worked out once per frame** (#54). The sliders, the Motion
  Limits rows and the viewport overlay used to work it out again each time they drew,
  several times a redraw. Now they share each rig's readings until something changes.
  - Measured on a 43-joint humanoid with speed and acceleration limits.
  - A redraw with nothing changed went from 4.6–5.0 ms more than an ignored rig to 1 ms.
  - A frame of playback went from 3.9–4.8 ms more to 2.3–2.8 ms.
- **A waypoint's marker is the waypoint.** Drag it, and the next Generate Motion re-aims
  every move to and from it, joint moves included. The joints are re-solved at the marker,
  walked there from the configuration taught so they keep it, and stored in its place as
  Update would store them. Generate Motion names the waypoints it re-solved, and refuses a
  marker the robot can't reach that way. Before, a joint move replayed the configuration
  taught at the marker's old place, with a warning.

### Removed

- **The bundled robot list** (#173): the 186 `robot_descriptions` robots, its curation, the
  Category filter and Show All Variants, and a pick's `git clone` command and Open
  Repository. Search Catalog… lists the Catalog Folder only. With none set it is greyed
  out, and Find a Robot says what the folder is, where to get it, and opens the
  preferences to set it. `tools/build_catalog.py` is gone with it.

### Fixed

- On robots with Root scaled up, Optimize Motion also tries a slower entry
  and exit along each line. It keeps the lower-cost result when the original
  solve stalls with high tool acceleration at a line end (#261).
- **Generate Motion and Optimize Motion** use Root's pose on each job frame.
  Running them from another frame no longer shifts the tool targets (#138).
- **Live IK and Optimize Motion** reuse shared solver functions across file loads
  while reading each robot's own model and limits. Optimize Motion releases
  job data when the operator ends (#245).
- **Live IK** now follows the last movement of a drag even when a slow robot
  skipped that update to keep the viewport responsive (#244).
- **Motion Check** now marks its report outdated when you change joint limits, move
  or reparent the tool, or edit a pose bone constraint. **Optimize Motion** also
  discards the old count of flagged moves after these edits (#234).
- **Development tools** now remove Windows junctions when you run `dev.py unlink`
  or switch checkouts with `dev.py link`. Both commands report removal failures (#128).
- **Go To Waypoint** now jumps to the waypoint's saved frame on a rig linked
  from a library saved before motions were introduced (#135).
- **GLB and glTF visuals** now join vertices split at sharp edges and UV seams,
  keeping the corner normals and UVs. Meshes with custom normals stay split
  when the source normals are unavailable. Reimporting can change vertex counts and
  indices, so check any edits or scripts that rely on vertex numbers (#188).
- **Check Again** now flags joint moves that miss a waypoint on its frame after
  you move the marker or its reference object, edit the pose or retime the keys (#139).
- **Robot imports** now apply nested MJCF frames and preserve a URDF mimic
  multiplier of zero. Missing meshes no longer trigger a recursive search
  for unrelated files with the same name (#246).
- **IK** handles half-turns about axes with mixed signs and retries PyRoki
  after a temporary failure. A refused bake leaves the comparison playing.
  Baking over dense keys and drawing the Bones list do less work (#246).
- **Renaming a robot no longer leaves an old solver behind** (#243). If its axes were
  changed after a rename, PyRoki kept solving for the old ones and reported success with
  the tool far from the target. A rename also no longer pulls an arm posed by hand back
  to its IK target, or discards the result of a running Optimize Motion.

- **Live IK follows the robot after undo and redo** (#242). It kept solving for the
  robot as it was before the undo: after undoing Set Tool the tool missed the target by
  the offset, and after undoing Add External Axis the arm stopped following.

- **MJCF robots import with the joint axes, limits and mesh scales they inherit** (#241).
  Values set through a body's `childclass`, a nested `<default>` class or a mesh's class
  were ignored: a UR5e had four of its six axes wrong and no limits. Collision shapes
  marked by such a class were shown as visuals. Capsules, cylinders and boxes given by
  `fromto`, and `xyaxes` orientations, are read too. Import an affected robot again to
  correct it.

- **Motion Check** flags outdated results after joint or IK curve edits, NLA
  playback changes and frame rate changes (#225). **Check Again** measures the
  edited animation and keeps Generate Motion's hand-edit warning intact.

- **Optimize Motion keeps moving through the exit of a long blend** (#222).
  A forward step near the edge could count as going backwards, making the tool
  rush through the edge and nearly stop on the following linear move.
- **A joint move into another plays within the timing it is sized for** (#180). Generate
  Motion keyed joints on Blender's Auto Clamped handles, which slope a key by its
  neighbours alone: a 0.1 rad move over 8 frames into a 1.1 rad move the same way over 40
  peaked at 1.72 times its average speed, where Resolve Overlaps sizes a joint move for
  1.5. A joint key between joint moves now has handles a third of the way to its
  neighbours: flat where the job starts and ends, a joint turns back or holds, a motion
  has Stop ticked, and at both ends of a joint move across a gap, which Resolve Overlaps
  sizes stopping at each; elsewhere carrying the joint through the waypoint at Blender's
  own slope, held to 1.5 times the slower move's average speed, so neither move goes
  faster than 1.5 times its own or accelerates harder than 6 times its change over its
  duration squared. Two even moves the same way, and a run of them, play as before. When
  you are editing one of your own NLA strips in tweak mode, the keys are shaped in that
  strip's time, where Blender puts them. Keys outside the job are left as Blender keys
  them, and so are those a linear move touches, except at a Stop or at the end of a joint
  move across a gap. Those keys aren't shaped because Optimize Motion starts from them:
  shaped, a test job's line came out of Optimize Motion ending at 1.44 m/s² instead of
  0.77 (#219). Blender's Default Interpolation never reached these keys: Python's
  `keyframe_insert` ignores it.

- **Memory no longer grows with each rig built.** PyRoki gives every robot it builds a
  joint variable class of its own, which JAX compares by identity, and Kinema made each
  rig's IK and Optimize Motion kernels functions of their own. So a second rig of the
  same robot, or the same rig built again, traced and lowered every kernel anew, and JAX
  kept each trace for the session: about 480 MB per rig built and optimized, on arm6.
  Robots with the same joint defaults now share one class, and every rig shares the IK
  kernel for each set of optional costs (singularity avoidance, an elbow goal) and the
  Optimize Motion kernel, which JAX traces once for each robot structure, job length and
  number of obstacles. A second rig of a robot already solved, or the same rig built
  again, traces nothing for its first IK solve or first Optimize Motion, which no longer
  reports a compile, and a session's memory grows only with robots of another structure. Opening a file or unregistering still drops them all.
  The in-Blender test suite, which builds a rig in most tests, peaked at 19 to 23 GB a
  process and now at 5 to 7, and runs in 8 minutes where it took 11½.
- **A Root scaled unevenly is refused** (#209). Scaled more along one axis than another,
  Root shears every rotation under it, and Generate Motion and Optimize Motion missed the
  waypoints' lines and turns: on arm6, Root at (2, 1, 1) left a line turned 22.9° off
  after Generate Motion, and 25.4 mm from its waypoint after Optimize Motion. Generate
  Motion, Check Again and Optimize Motion now refuse it, naming Root's scale, and refuse
  a Root whose scale is keyed to change or driven, naming the action the keys are in,
  wherever the keys play from: the active action, the job's, or an NLA strip holding Root
  at another size or mirrored. Scaled the same on every axis, or keyed to hold the size it has, Root
  is taken as before. The
  Motion Check is marked outdated while Root is refused.
- **The Graph Editor and Action Editor showed nothing after Generate Motion.** With the job
  laid out as NLA strips, no action is active, and those editors list only the active
  action's keys. **Graph Editor** now opens the job in NLA tweak mode on the last motion's
  strip, alone on the top Kinema track, where the job plays as before, and both editors list
  its keys. An action the robot has active, hand keys say, is what they list instead, and
  Graph Editor leaves it. **Done Editing Keys**, in the Motions panel, ends it, as Tab in the
  NLA editor does; so does Generate, Optimize or Bake when it writes the job, but not one
  that is refused. Check Motion reads the job as it plays.
- **A `.dae` mesh coloured by a texture imported grey** (#175). Its picture is now loaded
  from the file it names, beside the `.dae`, not packed, into an Image Texture on the
  mesh's UV map wired to Base Color, and Solid view shows the picture's mean colour.
  The UR15, UR18, UR20, UR30 and UR8 Long, the ANYmal B, C and D, and the A1 and
  Aliengo trunks are textured, but for ANYmal D's mount, pan and tilt, whose files
  declare no image for their texture to use. A picture that isn't there, or can't be read, leaves the
  material grey, as before, with a warning that names it. Each picture adds about 50 ms
  to an import at 2048 × 2048: ANYmal D's 14 took it from 0.75 s to 1.5 s.
- **A COLLADA mesh that declares `Y_UP` landed 90° about X off its link** (#186). RViz and
  Gazebo ignore a `.dae` file's `<up_axis>`, and a description's meshes are placed for what
  they show, so a robot whose meshes declare `Y_UP` came apart: the ABB IRB 4600 in two
  pieces, the Motoman SIA5D in three, the Laikago's thighs beside its hips. A robot import
  now ignores the up axis of every `.dae` it loads, as they do, and still applies
  `<unit meter>`. A robot built from such meshes is whole once imported again.
  *File > Import > COLLADA (.dae)* still turns a file for its up axis, unless **Apply Up
  Axis** is off.
- **Meshes at File Origin misplaced a mesh with a non-uniform scale under a turned
  origin** (#183). Undoing a `<mesh scale>` that differs per axis under a turned
  `<visual><origin>` skews, and an object's location, rotation and scale can't. What they
  can't hold now goes into the mesh, shape keys and all, and turning File Origin off or
  **Reset Meshes** takes it back out. A mesh shared with another object, such as a linked
  duplicate, is given a copy of its own first. Since it can change a mesh's geometry, File
  Origin refuses while a link mesh is in Edit Mode.
- **A link mesh with shape keys was shown away from its visual origin** (#181). The
  builder moves a mesh's `<visual><origin>`, `<mesh scale>` and the file's own correction
  into its geometry, but left its shape keys where the file put them, and Blender draws
  the mesh its shape keys make. A glTF morph target comes in as shape keys. They are now
  moved with it, so the mesh lands where the same mesh as `.stl` does, and **Meshes at
  File Origin** puts it back in the file's coordinates.
- **COLLADA and URDF colours were grey in Solid view** (#106). The materials Kinema makes
  for a `.dae` file and for a URDF `<color>` set their node colour but not the viewport
  colour, which is what Solid view draws. Both are now set, as the glTF and OBJ importers
  already did.
- **A linear move into a joint limit jumped a whole turn in playback** (#75). Live IK
  followed the line to the joint's stop, lost it, and then turned the joint a whole turn
  to the far side of its range in one frame. A move Generate Motion names as running into
  a limit now stops where the line meets it, as a controller's LIN stops at a software
  limit, and stands there until the move's last frame, where it is at its end waypoint.
  The goal goes on along the line, so the tool visibly leaves it, and the Motion Check
  flags the move. A hold on an object that moves stops the same way.
- **Live IK stalled with a joint pinned at its limit** (#56). On a Franka at rest the
  elbow is held at its limit just short of straight, where the arm is singular, and
  PyRoki stopped about 75 mm short of a target it could reach, on every solve, until
  the elbow was moved by hand. A PyRoki solve that misses with a free joint at a limit
  now solves once more with those joints moved halfway to the middle of their range,
  and keeps whichever comes closer. A solve that reaches its goal costs nothing more.
  The UR5e target the report started from sits on the edge of the arm's reach, with
  the elbow dead straight, and stays a best effort there.
- **The NumPy solver stopped short of a turn it had to make** (#102). With a goal read off
  Blender's float32 matrices, a turn of 0.02° (4e-4 rad) could read as none, and a solve
  that left the tool turned that far was reported as converged. The angle is now taken
  from its sine and cosine both.
- **An axis on the tool measures its offset from the current TCP, as the dialog says**
  (#77). The TCP was placed at the offset from the axis's own frame, which the base moves,
  so a 50 mm base moved the TCP 50 mm, and a turned one turned it, with the offset at zero.
  Now the TCP stays put unless the offset moves it.
- **Add External Axis previews the axis where it will go, as the rig stands** (#77). The
  preview drew the axis's rest-pose frame, so on a posed arm an axis on the tool showed
  where the tool would be at rest: 412.7 mm off on arm6. An axis under the robot was off
  the same way under a posed Root, and so was the robot's ghost. Now each goes where it
  will be seen once added.
- **A swivel no longer pulls a stretched arm's tool off a goal it can reach** (#50). Near
  full stretch the elbow's circle is smaller than the floor that keeps its goal off the
  shoulder-to-wrist line, and the floor applied there too, putting the goal where the
  elbow can't be. A straight arm7 lost 0.31 mm of tool to it. The floor now applies only
  to a wrist past the arm's reach, where it keeps the elbow from flipping.
- **Apply Solution leaves held joints as they are** (#50). Find Solutions stores each
  configuration as the rig shows it, so a rail held and dragged past its limit was stored
  at the limit, and applying a solution wrote that over its channel. Held joints are now
  skipped, as a live solve skips them.
- **The IK readout shows how many iterations PyRoki took** (#57). It always said `0 it`,
  which read as though the solver had done nothing; the count now comes from the solve.
- **Bake IK's Clear Existing Keys clears only the baked range** (#74). It removed the baked
  joints' whole curves, so a bake over part of a shot deleted every key those joints had
  outside it: an FK section after an IK one, or the rest of a job baked in part. Keys
  inside the range go, those between baked frames included when Step is above 1, and a
  curve is removed only once it's empty. A curve that is kept and muted, modified or
  baked to samples, which wouldn't play the solved poses, is refused, naming the joints,
  and the range is cleared in an NLA strip's own time in tweak mode.
- **COLLADA (`.dae`) meshes import as the file describes them.** Four bugs in the importer,
  found by kinema_catalog's mesh converter, which converts through it and measures the
  result:
  - **A file's own normals were lost.** They were set before the faces were marked smooth,
    and marking them smooth made Blender average them across every hard edge. Every `.dae`
    with normals came in with its seams and panel edges smeared; a flat-shaded box's corners
    sat 54.7° off its faces.
  - **A mesh whose material failed to load lost its placement.** Most often the material
    names a texture the file never declares. Where every material failed, the geometry came
    in once, without its node's position; where only some did, those parts were dropped
    without a warning. They are now read again without materials and placed where their
    nodes put them, with a warning naming how many.
  - **A `<lines>` primitive became triangles** that the file never had: two on Franka's
    link7.
  - **After a degenerate or duplicate face, every later face took the next one's normals
    and UVs.** Blender drops such faces, which CAD exports often carry, and the normals and
    UVs were then read by position. They are now dropped before the mesh is built.
- The **Default Solver** preference was never read: every new rig started on PyRoki,
  whatever it said. A new rig now starts on the solver it names.
- A robot whose linear move ended at a dragged marker jumped back to where that waypoint was
  taught, on the frame live IK handed over to the joint keys: after the job, or where a joint
  move began (#81). Those keys held the joints taught at the old place. They are now the
  ones re-solved at the marker.

- A linear move could turn the tool the long way round (#69). The IK goal's rotation was
  keyed as each waypoint's pose came, and a pair keyed in opposite quaternion hemispheres
  interpolated through the far side: a 20° turn went 340° the other way. Each key is now
  made compatible with the one before. A turn longer than 30° gets extra keys along it, so
  Blender's per-channel interpolation stays on the shortest turn.
- A linear move ran in whatever configuration its neighbours were keyed in (#70). Only the
  IK goal was keyed, so IK seeded every frame of the move from the next joint move's keys.
  The joints are now keyed at both ends, in the configurations those waypoints were taught
  in. A linear move whose ends were taught in different configurations is refused, because a
  straight line can't change configuration.
  - It can't change a joint's turns either. An end taught with a joint a whole turn from
    where the line arrives is the same pose, so it keeps the turn the line arrives with, as a
    KUKA LIN ignores its target's Turn. Seeded from the taught turn instead, IK would be
    pulled over to it part-way along the line, a whole turn in one frame.
  - Generate Motion names the joint and both values, and the move's row in the Motion Check
    keeps them, for anyone who meant the other turn and would rather re-teach.
- Bake IK threw away the joint moves of a generated job (#72). It solved IK on every frame,
  including those where the job keys live IK off, so the robot baked to a standstill. Where
  the live-IK switch is keyed, the bake now bakes what the job plays:
  - on frames where IK is off, it keeps the joints where playback puts them, NLA strips and
    blending included;
  - on frames where IK is on, it seeds IK from those same joints.

  With **Disable Live IK**, a keyed switch is now keyed off over the baked range and put back
  as it was on the frame after. Before, it was only set off, and its own curve switched it
  back on at the next frame change.
- PyRoki held an unlimited continuous joint to ±180° (#71). Wound past half a turn, a tool
  spindle or positioner was pulled back and the arm moved to make up for it; wound a turn
  and more, the solve failed. PyRoki now takes each joint's range and top speed from the
  rig:
  - unlimited joints are unlimited;
  - speeds are the bones', and Load Joint Limits reaches a compiled solver without
    compiling it again;
  - the URDF written for MJCF rigs and rigs with external axes carries each joint's own
    speed instead of 3.14.

## [0.6.0] - 2026-09-26

0.5.0 was about the choices inside a job. This release is about the cell around the robot and
the tool on it:

- the axes a robot is installed with that its description doesn't have: tracks, turntables,
  positioners and tool spindles;
- a TCP measured from the mounting flange, the way a tool's CAD is, and placed in a dialog
  that previews it;
- editing either without waiting on the solver to recompile, and without the robot jumping.

### Added

- **External axes** (#5): a track, rotary base, positioner, tool spindle or tool slide that
  the robot description doesn't have. **External Axes → Add External Axis…** opens a dialog
  with presets. You choose:
  - the mount: under the robot, on the tool, or standalone;
  - linear or rotary motion, and its direction;
  - limits and top speed;
  - where it sits relative to the current robot base or the tool frame;
  - where what it carries sits on it.

  While the dialog is open, the viewport previews the result: the placeholder, the travel
  between the end stops, and a ghost of the robot where it will stand. The dialog remembers
  its fields when it closes by losing focus. Adjusting the axis afterwards solves on NumPy
  and compiles PyRoki only once the adjusting is done.

  The axis is an ordinary joint bone, held for IK by default. It has a slider, keys, bake
  and a velocity check like any imported joint.
  - **Placement.** A new axis under the robot goes in under any already there, placed from
    just below the lowest one, so a second track carries the first. It moves everything
    riding the robot when its placement asks for that: bones, the axes above it, TCP, IK
    target, swivel, base meshes and waypoints. An axis on the tool carries the TCP.
  - **Removal** puts every one of those back, stacked axes in any order included. An object
    parented to the axis by hand stays where it is.
  - **Indices.** Waypoints and the keyframable IK tip are remapped by joint name, because
    an axis under the robot becomes joint 0.
  - **Placeholders.** The geometry is generated procedurally, so the extension ships no
    extra files.
  - **Solver.** A rig with an external axis gives PyRoki a model written from its own bones
    rather than reloading the description, so IK solves through the new axis.

- **Edit TCP…** (#63): a dialog that places the TCP by typed offset, on the 3D cursor, or on
  an object's origin (an empty, or the tool mesh). For the cursor and the object it shows the
  offset it will store, measured from the link as it stands, so a TCP can be picked off a
  tool on a posed robot. The viewport previews the new TCP beside the current one, and the
  dialog remembers its fields when it loses focus.

### Changed

- **Changing the TCP keeps the robot and the solver** (#60).
  - Set TCP no longer moves the arm: the IK target comes to the new TCP instead.
  - It no longer recompiles PyRoki when the TCP stays on the same joint: 5.1 s became
    0.01 s on the development machine. Removing and re-adding the IK target, and adding or
    removing the swivel, keep the compiled solver too.
  - Where a new solver is needed, for a TCP on another joint or for an external axis, live
    IK solves on NumPy until the edit is done, then compiles once. Bakes, Find Solutions,
    playback and rendering always use PyRoki.

### Fixed

- **A TCP offset of zero is the mounting flange** (#65). Offsets were measured from the last
  joint's link frame: on a KUKA, `link_6`, 28.5 mm inside the wrist. And with both `flange`
  and `tool0` in the description, the importer's default TCP landed on whichever came first.
  On the KR10 R1100-2 that was `flange`, whose approach axis lies in the flange face.
  - Kinema now records the mounting flange at import (`tool0`, else a `flange` turned Z out)
    and measures offsets from it, so a TCP from a tool's CAD goes in unchanged.
  - A fresh import puts the TCP on it with zero offsets.
  - Robots without one, and rigs built before, measure from the link frame as they did.
- **IK with the Root bone posed** (#61). Moving or turning Root, say to hang the robot upside
  down, left the tool off its target by Root's own pose: 0.2 m off for a 0.2 m move, up to
  1.6 m off upside down. The solvers work with Root at rest, and the goal now has Root's pose
  taken out before it is solved for. This covers the live solve, Find Solutions and the
  swivel's elbow goal.

## [0.5.0] - 2026-09-23

0.4.0 taught a robot a job. This release is about the choices inside that job, and whether a
real robot could carry it out:

- which of a pose's configurations the arm takes;
- what a rail, a gantry or a seventh axis does while the tool holds still;
- whether the motion is one the robot's motors can follow.

### Added

- **Find Solutions**, in the IK panel: the other arm configurations that reach the same tool
  pose. A six-axis arm can reach one up to eight different ways — elbow bent one way or the
  other, wrist flipped, base swung round behind — and until now you got whichever one the
  solver landed on from wherever the arm happened to be.

  PyRoki is a nonlinear solver rather than an analytic one, so it does not enumerate
  branches; it converges to whichever is nearest its seed. They are therefore *found* rather
  than derived: seed from configurations scattered across the joint limits, solve each, keep
  the ones that reached the goal, fold away the duplicates. That makes the result a lower
  bound, and the panel says so rather than claiming to have enumerated anything.

  The ◀ ▶ arrows cycle through what turned up, and applying one only writes joint values —
  so **Key All** keyframes it and it bakes like anything else. Solutions belong to one goal
  pose; move the target and the panel reports them stale instead of offering configurations
  for a pose the robot is no longer being asked to reach.

  On a KR120 at a working pose this finds the arm you are in plus the wrist-flipped one,
  with the tool holding to 0.008 mm across the switch.

- **Held joints, for rails, gantries and turntables.** Pin a joint in the Joints panel and IK
  solves the rest of the chain around it, while you move the pinned joint with its own slider
  or bone and the tool stays put. **Add IK Target** pins rails automatically: while a chain
  has more than six unheld joints, its prismatic joints are held, base first, so a six-axis
  arm on a rail gets its rail held and nothing else. The pin is keyframable.

  PyRoki holds a joint with a cost that is always part of the compiled problem, so pinning
  one needs no recompile. The held value is restored exactly after every solve, so a rail
  can't creep. The NumPy fallback and Find Solutions respect the pin too.

- **An elbow swivel for seven-axis arms.** **Add Elbow Swivel** puts a ring on the
  shoulder-to-wrist line, and turning it swings the elbow round that line while the tool
  holds. The ring follows the arm through Blender's own constraints. Its single rotation
  channel is the elbow's angle, keyframable as one curve and shown as a **Swivel** slider.

  Its goal is a point on the circle the elbow can actually reach, built about the wrist
  centre where the tool is going rather than where it is, so the single live update a drag
  produces already reaches the tool. A target dragged past reach leaves the elbow on its
  side instead of flipping it over. The free-floating elbow target this replaces, which never
  shipped, pulled toward wherever it was dragged and gave up tool accuracy there. On the
  `arm7` fixture the swivel keeps the tool within 0.0003 mm at every strength from 0.5 to 20,
  where the free target cost 0.55 mm at 2 and 30.7 mm at 20. Adding a swivel doesn't move
  the arm. It is offered only when more than six joints are left to IK, and it needs the
  PyRoki solver.

- **Joint velocity limits.** A joint moving faster than its limit at the current frame is
  flagged in red in two places: its slider in the Joints panel, and its own dial or arrow in
  the viewport, labelled with its speed as a percentage of the limit. A new **Velocity
  Limits** section lists every joint's speed against its limit. **Ignore Velocity Limits**
  turns the warnings off for one rig.

  The limits come from the description's `<limit velocity>`. **Load Joint Limits…** reads a
  MoveIt or ros2_control `joint_limits.yaml` over them, joint by joint. A keyed joint is
  measured exactly, from its own curve, however the frame was reached. A joint driven by live
  IK is measured against the pose one frame earlier, which playback and stepping provide.
  Rigs imported before this carry no limits: import again, or load a `joint_limits.yaml`.

### Changed

- **The bundled wheels are exactly the versions `uv.lock` pins.** They used to be whatever
  PyPI had newest when the payload was fetched. So 0.4.0 shipped lxml 6.1.3 while every test
  ran against 6.1.2, and a later build picked up rospkg 1.6.3 the same way. Payload and lock
  now agree, and a test fails if they part.
- **rospkg 1.6.3.** It was 1.6.2 in 0.4.0. lxml stays at 6.1.3, now tested.

## [0.4.0] - 2026-09-07

The KUKA descriptions that would not import correctly, and then the thing that became
worth building once they did.

A KR120 imported with its bones up to 5° away from the geometry they were supposed to
carry — 0.22 m of error at the flange — because its URDF forbids its own zero pose, which
is true of every KUKA quantec. Chasing that turned up two more: link meshes landing with
their origins metres underground, and collision geometry that was parsed and then thrown
away. With those fixed, the robots stood where their descriptions said, and the question
stopped being *how do I get this robot into Blender* and became *what do I want it to do*.

**Waypoints** are the answer to the second question, and the headline here. Everything
before them in this list is what had to be true first.

### Added

- **Collision geometry**, behind a new **Import Collision Meshes** option, off by default.
  A URDF describes a robot twice — what it looks like, and the coarse hulls a planner
  sweeps — and Kinema only ever loaded the first. On a KR120 that is seven STL hulls
  alongside the visual geometry.

  Both kinds now go into their own collection under the robot's, `<robot> Visual` and
  `<robot> Collision`, so either can be hidden as a group: see the robot without the hulls
  over it, or hide the robot and check the hulls alone. Collision starts hidden — with the
  collection's eye rather than its monitor toggle, which would drop the objects from the
  depsgraph and leave their placement stale — and draws as wire, so a hull switched on over
  the robot reads as the envelope it is.

  For **MJCF**, geoms in groups 3 to 5 now become collision geometry instead of being
  dropped. MuJoCo has no visual/collision distinction in the format, so the group is the
  whole signal; anything else stays visual, which is the only safe default for a model that
  groups nothing. Silently losing a model's hulls was the worse trade.

- **Meshes at File Origin**, a checkbox beside Reset Meshes. Improving a robot's geometry
  means editing a mesh and writing it back as a drop-in replacement for the file the URDF
  points at — and exporters write world space, so the mesh has to actually *be* at that
  file's coordinates. On the rig it never is: the link frame, the visual origin, the mesh
  scale and the file's own units and up-axis all stand between the two.

  Ticking the box sends every link mesh to the coordinates its own file uses; unticking puts
  them back exactly. On a KR120 that means `link_4` lands at its `.dae`'s own bounds, in the
  frame that file was authored in, ready to edit and export. The meshes stay parented, so
  posing the rig while it is on drags them — the panel says so, and unticking is the way
  back.

  Rigs imported before this release recorded nothing about what was baked into their
  vertices, so the file's coordinates are genuinely unrecoverable for them; the operator says
  so rather than moving them somewhere wrong.

- **A warning when a URDF's zero pose is outside a joint's limits.** The rig still rests at
  the nearest allowed value, which is the honest answer — the robot genuinely cannot stand
  where the description says — but arriving there silently is confusing, and Rest Pose
  cannot undo it. The message names the joint, its range, and where the rig will rest, and
  points at the "Enforce Joint Limits" option for seeing the URDF's own zero pose.

- **Waypoints**, and motion generated from them — the answer to what a rigged robot should
  actually *do*. Until now the only motion authoring was keyframing the IK target by hand,
  which is the same workflow as animating any Empty, so nothing about it was robot-shaped.

  Pose the robot and press Record. Each waypoint stores the tool pose *and* the joint vector
  it was taught in, because a pose alone does not say which of up to eight solutions you
  meant; Go To restores that exact configuration instead of re-solving. Every waypoint also
  gets an Empty in the viewport, so one can be snapped to a feature on the part being worked,
  and dragging it re-aims the move.

  **Time is the ordering.** A waypoint carries a frame, not a list position, so there is no
  second order to keep in sync — retime a move in its row and regenerate, and no two
  waypoints may share a frame. Each row says how the robot arrives there: **Joint** to
  interpolate the joints, **Linear** to drive the tool along the straight line between two
  poses. On a KR120 a linear move holds that line to 0.002 mm over a 300 mm plunge.

  Generate Motion writes ordinary keyframes: joint channels for joint moves, the IK goal for
  linear ones, and the live-IK switch keyed so each span is solved the way it should be.
  Nothing about the result is special, which is the point — Blender's own graph editor
  shapes it afterwards, and Bake IK to Keyframes still turns it into plain joint curves that
  render with the add-on gone. Regenerating clears only the frames the job owns, so
  animation outside it survives.

### Changed

- **Link mesh origins now sit on their link frames.** A URDF is free to author every mesh in
  one shared frame and correct with a large `<visual><origin>`, and the KUKA quantec
  descriptions do exactly that — which put `link_3` through `link_6` at object origins of
  (1.15, 0, −1.15), metres underground and nowhere near their geometry. Blender draws a
  parent relationship line from an object's origin, so the viewport filled with dashed lines
  converging on a point under the floor, and selecting a link put its origin gizmo somewhere
  unrelated to the part.

  The visual origin now goes into the vertices along with the mesh scale and the file's own
  unit and up-axis correction, leaving the link frame alone as the object's transform. For an
  actuated link that is the bone's own head, so a relationship line is one bone long. Nothing
  renders differently: it is the same product, split between the geometry and the transform
  in a different place.

- **`rospkg` moves to 1.6.2** in the bundled wheel payload.

### Fixed

- **Link meshes drifting away from their bones**, on any robot whose URDF zero pose its own
  joint limits forbid. Every KUKA quantec is one — `kr120_r2700_2`, `kr150_r3100_2`, the
  `kr210` family, `kr240`, `kr300`, `kr340`, `kr500` all limit `joint_2` to a range ending
  below zero, because the real A2 axis cannot reach 0°. The rig imported with its bones
  rotated up to 5° away from the geometry they were supposed to carry: 0.22 m of error at
  a KR120's flange, growing along the arm, with the solver targeting one pose and the
  screen showing another.

  Meshes were placed by assigning `matrix_world`, which Blender resolves against the parent
  bone's *evaluated* pose — and the limit constraints, added a step earlier, had already
  pulled the bones off the rest pose. The placement cancelled the clamp instead of following
  it, and the cancellation was baked in permanently. Placement is now computed from each
  bone's rest matrix, so where a mesh sits relative to its bone no longer depends on whether
  a constraint happened to be evaluated first.

## [0.3.2] - 2026-09-04

Real robot descriptions, from the repositories they actually ship in.

Two of the most widely used ROS description repositories would not import: a KUKA LBR iiwa
because its xacro reaches into a sibling package for its materials, and a Universal Robots
arm because its xacro requires an argument. Neither is unusual — that is simply how vendor
descriptions are laid out — and behind each was a small stack of further defects that only
became visible once the one in front was fixed.

Nothing here changes an existing rig. If your robots already import, this release is about
the ones that did not.

### Added

- **Xacro arguments.** A field in the import options — file picker and sidebar both — taking
  the syntax the `xacro` command line uses: `name:=ur5e ur_type:=ur5e`. Some descriptions
  cannot render without one. The Universal Robots `ur.urdf.xacro` opens by using `$(arg name)`
  on the line *above* the one that declares it, so its default never applies and the file
  simply will not load unless you supply a name.

  Pick a `.xacro` and the file browser now lists the arguments it declares, with their
  defaults, so you can see what it wants before importing rather than after failing. Get one
  wrong and the error names the argument xacro asked for and lists the rest, instead of
  `Undefined substitution argument name`.

  The arguments are stored on the rig, because the solver reloads the description later to
  build its model — a rig that imported cleanly and then quietly lost PyRoki would be a poor
  trade.
- **Package Search Paths** in the preferences: extra directories to find ROS packages in,
  searched in addition to the repository holding the file. For a cell whose macros live in a
  different repository from its robots.

### Fixed

- **Xacro robots that reach into a sibling package now import.** A ROS description
  repository puts packages side by side, and a robot in one routinely includes files from
  another — a KUKA LBR iiwa pulls its materials from `kuka_resources` next door. Kinema never
  told the xacro renderer where those packages were, so any cross-package `$(find …)` failed
  with `PackageNotFoundError` even though the package was sitting in the same clone. This
  blocked most vendor description repos, not one robot.
- **Mesh paths in rendered xacros resolved to the wrong place on Windows.** Rendering a xacro
  rewrites every `package://` reference into a `file://` URI, and on Windows the drive letter
  ends up in the URI's authority rather than its path — so Kinema, which read only the path,
  either got nothing at all or a path with the drive silently removed. It fell back to the
  description's own directory, which exists, so the robot imported without a single mesh and
  without an error.
- **Xacro rigs no longer lose the PyRoki solver.** The solver reloads the description to
  build its model, and handed the xacro to the URDF parser unrendered — so `$(arg …)` reached
  a float parser and the rig dropped to the NumPy fallback with
  `could not convert string to float: '$(arg'`. Silently, because falling back is what
  happens whenever the reload fails, and 38 of the catalogue's robots ship only a xacro.
- **A package is now identified by the name it declares**, not by the name of the folder it
  sits in. `Universal_Robots_ROS2_Description` declares itself `ur_description`, so every
  `$(find ur_description)` inside it failed to resolve. Both names work, since descriptions
  in the wild reference either.
- **A package whose `package.xml` is not plain ASCII no longer breaks the import.** The file
  is parsed as XML rather than read with the system codec, so a maintainer's name with an
  accent in it stops mattering — on Windows this crashed with
  `'charmap' codec can't decode byte 0x9d`.

### Changed

- **Package discovery is bounded to the checkout.** Kinema used to look for ROS packages by
  scanning several directories above the description, which for a robot saved anywhere near
  a drive root meant scanning the entire drive — no error, just an import that never
  finished. It now searches the containing package's parent, stops at a repository boundary,
  and never walks to a filesystem root.

## [0.3.1] - 2026-09-03

Clears the warning triangle Blender puts on Kinema in *Preferences → Add-ons*. Nothing about
using the add-on changes.

### Fixed

- **28 extension policy violations.** Blender flags any module loaded from inside an
  extension's folder that is not named under the extension's own package, and any
  `sys.path` entry pointing inside it. Kinema tripped both: the vendored PyRoki and jaxls
  source was put on `sys.path` and imported under its own top-level names, giving one
  warning per vendored module plus one for the path. Present since 0.2.0.

  The two packages now import as part of the add-on, so nothing goes on `sys.path` and every
  module is namespaced. This is what the extensions.blender.org review was asking for, and
  it confirms vendored source is allowed — it just has to live under the add-on's name.

### Removed

- **`jaxls/_py310`** from the vendored payload: 13 files selected by `sys.version_info` for
  Python 3.10 and 3.11, which Blender 5.2's Python 3.13 can never reach.

## [0.3.0] - 2026-09-03

Kinema no longer downloads anything, starts no threads, and writes nothing to your
environment. The robot catalogue stays, and gets better at the part it was always best at —
telling you which of 186 robots exists, where it lives and which file to open — but fetching
one is now your `git clone`, not a hidden network call from an add-on.

All of this is what the Blender extension guidelines ask for, and every piece of it makes
the add-on more honest about what it does when you press a button. The one visible cost is
that importing a robot now blocks Blender while it works.

### Changed

- **Importing a robot blocks.** It used to parse on a background thread and build the rig
  across timer ticks, so the viewport stayed live and Esc could cancel. Extensions may not
  start threads, and that machinery bought responsiveness and nothing else — so an import is
  now a wait cursor and a pause: a second or two for an arm, longer for a humanoid, where
  the time goes on one Blender mesh-importer call per visual.
- **The catalogue is offline.** *Import from Catalog* is now **Browse Robot Catalog**: search
  186 robots by name, maker or category, pick one, and Kinema puts a `git clone` command on
  your clipboard along with the pinned revision and the path of the description file inside
  that repository. Load the file with *Import URDF File…* as usual. The catalogue data ships
  in the extension as JSON, generated by `tools/build_catalog.py`.
- **Curated entries.** The catalogue can now mark a robot as a duplicate, broken or only
  partly supported, with a note and a pointer to the entry to use instead. Marked entries are
  hidden until you tick **Show all variants**, so searching "UR5e" stops returning three of
  them.

### Fixed

- **Importing a xacro failed on Windows**, always, with `WinError 32`. The renderer handed
  the parser a temporary file it was still holding open, which Windows will not allow a
  second handle on. 38 of the catalogue's robots ship only a xacro, so this closed off all of
  them. Now covered by tests.
- **Kinema silenced every other add-on's logging.** Muting the solver's per-solve output
  called loguru's `logger.remove()`, which drops every sink in the process — including those
  belonging to other add-ons, since loguru's logger is a process-wide singleton. It now
  disables just its own vendored packages.

### Removed

- The **network permission**. The extension no longer declares or uses one.
- **Every thread.** The solver's background preload and the import worker are both gone, and
  with them the **Preload Solver in Background** preference. The solver stack is imported on
  first use instead, which costs 2–5 s once per session at the first solve.
- **Every environment variable Kinema set**: `JAX_PLATFORMS`, `JAX_ENABLE_X64` and
  `ROBOT_DESCRIPTIONS_CACHE`. 64-bit mode moved to `jax.config.update` after the import; the
  CPU pin turned out to have nothing to pin, since only the CPU `jaxlib` wheels are bundled;
  and the cache variable went with the **Robot Cache** preference, which is also gone.
- Ten wheels from the payload. `robot-descriptions`, `GitPython`, `gitdb` and `smmap` went
  with the downloading catalogue. `packaging`, `setuptools`, `docutils` and `pyparsing`
  satisfied nothing at all — transitive requirements of a package that was never bundled,
  and three of them Blender already provides. `tqdm` and `typeguard` turned out to be the
  same story: nothing in Kinema or the vendored solver imports either, and nothing requires
  them. The payload is **38 wheels, down from 48** — 28 per platform, since five are
  compiled once each for Windows, Linux and macOS.

Rigs built by 0.2.0 or earlier from the downloading catalogue will report that their
description can no longer be reloaded; re-import it from disk to restore the PyRoki solver.

## [0.2.0] - 2026-09-01

Dressing and aiming. A robot can now carry the things that make it a working cell — a
gripper, a tool, a cable harness — and the solver can be pointed at any bone in the chain,
keyframe included. The tool frame became something you place and offset from the panel
rather than something you fight in Edit mode.

Requires Blender 5.2 LTS or newer; every dependency still ships inside the extension zip.

### Added

- A **Bones** list in the sidebar, one row per bone, that does the two things you reach for
  once a rig is imported: aim the solver at a bone, and hang something off it.
- **Attachments.** Pick an object or a collection in a bone's row and a linked copy rides
  that bone — a gripper on the flange, a cable harness down the forearm. The copy shares
  its mesh and materials with the source, so the same harness can dress six links and still
  be edited in one place, and the source may live in any scene in the file. It arrives as a
  placement and nothing more: the source's animation and constraints are stripped, so
  nothing reaches in from outside to move it.
- Offsets are measured from the bone's **head**, not the tail Blender's own bone parenting
  uses, so the attachment's plain location/rotation/scale *is* its offset from the joint —
  editable in the sidebar or with G/R/S, and keyframable. The panel edits whichever rotation
  channel the attachment's rotation mode actually uses.
- Clearing a row's picker removes the copy; the **✕** button unparents it and leaves it in
  the scene exactly where it appears.
- **A keyframable IK target bone.** The solver's tip is now a property on the rig rather
  than the position of the TCP marker, so it can be changed from the panel without entering
  Pose mode — and keyed, so a shot can hand the goal from the wrist to the elbow part-way
  through. Aiming at a bone further up the chain is how you cut a gripper's joints out of a
  redundant solve; that previously needed a script.
- **Key Target Bone**, which keys the target with stepped interpolation. The target is an
  index, not a quantity: interpolated, a hand-off from the tool point to joint 3 would pass
  through joints 1 and 2 on the frames between and solve two chains nobody asked for.
- Baking follows a keyed target across the range, keying every joint active anywhere in it.

- **A tool offset you can type.** The Tool Centre Point panel gains a parent-bone field and
  six fields — location and roll/pitch/yaw — that place the TCP relative to the flange's own
  link frame. The angles use URDF's convention (`Rz(y) @ Ry(p) @ Rx(r)`), so an offset copied
  out of a description can be typed in unchanged. Mounting a tool 150 mm off the flange no
  longer means adding a bone by hand and positioning it in Edit mode.
- The panel reports the tool's orientation beside its position, and the offset the importer
  recorded — which is rarely zero, because the tool frame usually sits behind one or more
  fixed joints from the last actuated one, and fixed joints get no bone to show it.

- **Reset Meshes**, beside *Rest Pose*, puts every link mesh back where the importer placed
  it. Link meshes are also locked now, so a stray grab is harder to have in the first place.

### Fixed

- **A mesh file's own units and up-axis were discarded** ([#12]). The COLLADA reader works
  them out — that is most of why it exists — and the rig builder then overwrote the result,
  so a millimetre `.dae` imported a thousand times too large and a Y-up one lay on its side.
  A test proved the correction was *computed*; none proved it survived the rig build.
- **A URDF `<mesh scale>` was parked in the object's scale instead of applied** ([#12]). The
  link looked right, but modifiers, physics and exporters that do not bake transforms all
  quietly used the unscaled mesh. Both the scale and the file's own correction now go into
  the geometry, so link meshes arrive at a scale of 1.
- **`<mesh scale="0.001"/>` aborted the whole import** ([#12]). The single-value shorthand
  comes back from the URDF parser as a bare number, which failed deep enough in the builder
  to take the entire robot with it rather than the one visual.
- **A link mesh moved by accident could not be put back** ([#14]). *Rest Pose* only returns
  the joints, and a mesh keeps its whole placement in its own transform channels, so a stray
  G/R/S destroyed the only copy of it. The placement is now recorded at import.
- A mirrored `<mesh scale>` — used by symmetric robots to reuse one file for a left and a
  right part — left the normals inside out.
- *Move TCP to Active Bone* could refuse **after** making the rig active and dropping it into
  Object mode, leaving you somewhere other than where you started ([#19]).
- A rig whose TCP bone had been deleted still offered *Update TCP* while reporting that it
  had no TCP ([#19]).
- **Clicking *Move TCP to Active Bone* raised `AttributeError: 'Bone' object has no
  attribute 'select'`** ([#16]). `bpy.types.Bone` carries no selection flag in Blender 5.x,
  and the operator's fallback read one whenever there was no active pose bone — which is
  always, in Object mode, so a freshly imported rig failed every time. It now takes the bone
  from the panel, the active pose bone, or the active edit bone, and says so plainly when it
  has none.
- **Re-placing the TCP flipped its orientation.** The importer built it from the URDF link
  frame, but *Move TCP to Active Bone* built it from the bone's own — and Kinema aligns each
  joint bone's Y to the joint axis, so the two disagree. Putting the TCP back on the last
  link left its Z pointing the wrong way, fixable only by hand in Edit mode. Both routes now
  build from the link frame.
- The TCP marker's two transverse axes were the same length and its approach axis had no
  arrowhead, so the widget showed where the tool was and roughly which line it lay on, but
  not which way it pointed or which way up it was. The approach axis is now arrowed, and the
  other two differ in length from each other.
- *Move TCP to Active Bone* wrote the **bone** name into `kinema_tcp_link` while the importer
  wrote the **URDF link**, so the panel's `Link:` label showed a bone as soon as the button
  had been used once.
- Placing the TCP on the IK control — the likeliest thing selected in Pose mode once IK
  exists — left the marker riding the goal it defines, which silently dropped the rig to the
  NumPy solver. Only joint bones are accepted now.
- *Move TCP to Active Bone* re-roots the IK chain, but the bone keeps its name, so the
  cached solver was not rebuilt and went on driving the old chain. It now invalidates.

[#12]: https://github.com/ebgenius/kinema/issues/12
[#14]: https://github.com/ebgenius/kinema/issues/14
[#16]: https://github.com/ebgenius/kinema/issues/16
[#19]: https://github.com/ebgenius/kinema/issues/19
- Baking solved every frame twice — once through the frame-change handler that `frame_set`
  fires, once in the bake loop — and on a rig whose target changed mid-range the two could
  disagree.
- F-curve lookups walked every slot of an Action. Two rigs sharing one could have the wrong
  rig's channels read, re-keyed, or cleared.

## [0.1.0] - 2026-08-29

First release. Kinema turns a robot description into a single animation-ready Blender
armature: one bone per joint, real limits, IK solved by [PyRoki], and a bake step so the
finished .blend renders without the add-on installed. Requires Blender 5.2 LTS or newer;
every dependency ships inside the extension zip.

Known limitations are listed in the [README](README.md#known-limitations) — ball joints
are rejected, the first IK solve compiles for ~14 s, and Windows needs long paths enabled.

### Added

#### Import

- Import from a catalog of 186 robots, filterable by category — arms, dual arms, end
  effectors, humanoids, quadrupeds, bipeds, mobile manipulators, wheeled robots, drones.
  Descriptions download on first use over HTTPS, with no `git` binary required.
- Import a local URDF, xacro or MJCF file, with `package://` references resolved by
  searching the file's own directory tree.
- MJCF descriptions read into the same internal model as URDF, accounting for MJCF's
  degree-valued angles, multiple joints per body, and per-joint pivots.
- A COLLADA (`.dae`) reader, also exposed as *File > Import > COLLADA*, restoring the
  format Blender 5.0 removed. It honours `<unit meter>` and `<up_axis>`, which is what
  most ROS and Gazebo descriptions need to arrive at the right scale and the right way up.
- Imports do not block Blender. Downloading and parsing run on a worker thread, rig
  building is spread across modal timer ticks, progress is reported, and Esc cancels.
  Blender's offline mode is honoured.

#### The rig

- One armature per robot, with one 1-DoF bone per actuated joint and the bone's local Y
  aligned to the joint axis, so a single channel *is* the joint value and every other
  channel is locked.
- Joint limits from the description, applied as constraints and optional, so a shot can be
  posed past a robot's real travel. Continuous joints stay unbounded and keep their
  multi-turn spins.
- Fixed joints get no bone; their transforms fold into the chain, so meshes and tool frames
  still land exactly where the description puts them.
- Bones sorted into `Kinema/FK`, `Kinema/IK`, `Kinema/TCP` and `Kinema/Mechanism`
  collections, with custom shapes, so an animator sees controls and not machinery.
- Link meshes parented rigidly to bones rather than skinned, because robot links are rigid
  bodies.
- A tool centre point bone, created at import or moved onto any bone afterwards.
- Joint names, types, limits, axes and link corrections stored on the bones, so a saved
  .blend keeps working on a machine that has never seen the original description.

#### Inverse kinematics

- A keyframable IK target bone that behaves like an ordinary Blender IK control but is
  solved by [PyRoki], a nonlinear least-squares solver that respects joint limits and
  steers away from singularities.
- A pure-NumPy damped-least-squares fallback that needs nothing but the rig itself, used
  when JAX is unavailable or still loading. The backend is switchable per rig, including
  off.
- Live solving as the target moves, with a solve budget that skips updates rather than
  dragging the viewport down on very high-DoF rigs.
- *Bake to Keyframes*, which solves a frame range and writes plain FK keyframes. After
  baking, the .blend animates and renders with Kinema uninstalled.

#### Downloads and cache

- Per-robot fetching for large monorepos. `mujoco_menagerie` is 1.64 GB and backs 49 of
  the 186 catalog robots, so Kinema downloads only the subdirectory a robot needs: a
  Unitree Go2 costs 31 MB instead of 1.7 GB. An existing full checkout is reused, and a
  second robot from the same repository is added incrementally.
- The cache lives at `~/.cache/robot_descriptions`, shared with `robot_descriptions.py`,
  and honours `ROBOT_DESCRIPTIONS_CACHE` and the *Robot Cache* preference.

#### Packaging

- Three per-platform extension zips: `linux-x64` (138.7 MB), `windows-x64` (118.8 MB),
  `macos-arm64` (102.0 MB). Every dependency is bundled and nothing is installed at
  runtime.
- Preferences for the default solver, background preloading of the solver stack, the live
  solve budget, the cache location, debug logging, and a dependency status readout.

[PyRoki]: https://github.com/chungmin99/pyroki

[Unreleased]: https://github.com/ebgenius/kinema/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/ebgenius/kinema/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/ebgenius/kinema/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ebgenius/kinema/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ebgenius/kinema/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/ebgenius/kinema/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/ebgenius/kinema/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ebgenius/kinema/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ebgenius/kinema/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ebgenius/kinema/releases/tag/v0.1.0



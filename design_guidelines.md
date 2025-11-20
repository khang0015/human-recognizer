# Design Guidelines: Human Action Recognition Application

## Design Approach

**Selected Approach:** Design System-Based (Material Design principles)
**Rationale:** This is a utility-focused ML/AI tool where clarity, efficiency, and immediate usability take priority over visual storytelling. Material Design's emphasis on clear hierarchy, tactile feedback, and structured layouts suits technical applications.

## Core Design Elements

### Typography
- **Primary Font:** Inter (Google Fonts)
- **Heading Scale:** 
  - Main title: text-3xl font-bold
  - Section headers: text-xl font-semibold
  - Labels: text-sm font-medium uppercase tracking-wide
  - Body text: text-base
  - Small text/metadata: text-sm
- **Hierarchy:** Bold weights for interactive elements, medium for labels, regular for descriptive text

### Layout System
**Spacing Units:** Tailwind units of 2, 4, 6, 8, 12, and 16
- Consistent padding: p-8 for main container, p-6 for cards
- Vertical rhythm: space-y-6 between major sections
- Component spacing: gap-4 for grouped elements
- Button padding: px-6 py-3 for primary actions

### Layout Structure
**Single-Page Application:**
- Max-width container: max-w-4xl mx-auto (centered, focused layout)
- Vertical flow with distinct sections
- No hero image (utility tool, not marketing page)
- Responsive padding: px-4 md:px-8

## Component Library

### 1. Upload Zone (Primary Component)
**Design:** Large, prominent drag-and-drop area
- Border: Dashed border (border-dashed border-2) with rounded-xl
- Height: min-h-64 for adequate drop target
- Center-aligned content with icon, text hierarchy
- States: Default, Hover (enhanced border), Drag-over (visual feedback), Disabled
- Icon: Upload cloud icon from Heroicons (size w-16 h-16)

### 2. File Selector Button
**Design:** Secondary action within upload zone
- Style: Outlined button with border-2
- Text: "Browse Files" with text-sm font-medium
- Padding: px-4 py-2

### 3. File Preview Card
**Design:** Compact card displaying selected file
- Layout: Horizontal flex with thumbnail, filename, file size, remove icon
- Thumbnail: 80px square for images/video, rounded-lg
- Remove button: Icon-only with hover state (Heroicons X icon)
- File info: Two-line layout (filename bold, size/type lighter)

### 4. Process Button
**Design:** Primary CTA
- Full-width on mobile, inline on desktop
- Size: Large (px-8 py-4)
- Text: "Process Action Recognition" with text-base font-semibold
- Disabled state: Reduced opacity with cursor-not-allowed
- Icon: Right-pointing arrow (Heroicons) after text

### 5. Loading State
**Design:** Overlay spinner during processing
- Semi-transparent backdrop over upload area
- Centered spinner (w-12 h-12 animate-spin)
- Loading text: "Processing your file..." below spinner
- Use Heroicons "arrow-path" as spinner icon

### 6. Results Display
**Design:** Card-based results section
- Main card with rounded-lg, p-8
- Two-column grid on desktop (grid-cols-2 gap-6)
- **Action Label:** Large display (text-4xl font-bold) as primary focus
- **Confidence Score:** 
  - Display as percentage with large text (text-2xl)
  - Progress bar visualization (h-3 rounded-full with filled portion)
- **Raw JSON Toggle:** Collapsible section with code block styling
- Success icon: Checkmark (Heroicons) next to action label

### 7. Error Handling
**Design:** Toast notification system
- Position: Fixed top-right (top-4 right-4)
- Style: Rounded-lg card with border-l-4 accent
- Auto-dismiss after 5 seconds with smooth fade
- Icon: Alert icon (Heroicons) aligned left
- Max-width: max-w-md

### 8. Reset Button
**Design:** Secondary action in results view
- Style: Text button with icon (Heroicons arrow-path)
- Text: "Upload Another File"
- Position: Below results card

## Iconography
**Library:** Heroicons (via CDN)
**Icons Used:**
- cloud-arrow-up: Upload zone
- x-mark: Remove file
- arrow-path: Loading spinner & reset
- check-circle: Success state
- exclamation-triangle: Error state
- arrow-right: Process button

## Component States & Interactions

### Interactive States (All Components)
- **Hover:** Subtle transform (scale-102 or brightness adjustment)
- **Active:** Visual press feedback
- **Focus:** Visible focus ring (ring-2 ring-offset-2)
- **Disabled:** opacity-50 cursor-not-allowed

### File Upload Flow States
1. Empty state (Upload zone prominent)
2. File selected (Preview card visible, Process button enabled)
3. Processing (Loading overlay, disabled interactions)
4. Results (Results card displayed, Reset button available)
5. Error (Toast notification, maintain previous state)

## Responsive Behavior
- **Mobile (< 768px):** 
  - Single column layout
  - Full-width buttons
  - Reduced padding (p-4)
  - Stack result metrics vertically
- **Desktop (≥ 768px):**
  - Spacious layout with max-w-4xl container
  - Two-column results grid
  - Inline action buttons

## Animations
**Minimal, purposeful animations only:**
- Fade-in for results (300ms ease-out)
- Toast slide-in from right (200ms ease-out)
- Spinner rotation (animate-spin)
- Drag-over state transition (150ms)

## Accessibility
- All interactive elements keyboard accessible
- ARIA labels for icon-only buttons
- Error messages with aria-live="polite"
- Focus management (auto-focus on error messages)
- File input properly labeled with for/id attributes
- Sufficient contrast ratios for all text

## Images
**No images required** - This is a utility application where user-uploaded content is the only visual media. The interface relies on icons, typography, and structured layouts rather than decorative imagery.